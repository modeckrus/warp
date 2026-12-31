//! Agent Mode turns served by a user-configured OpenAI-compatible endpoint instead of
//! warp-server.
//!
//! The conversation stays owned by the client: this module answers a multi-agent request with
//! the same event shape warp-server streams (init → client actions → finished), but the model
//! comes from the endpoint configured under Settings → Warp Agent → Custom Inference. History is
//! rebuilt from the request's task context on every turn, so nothing is kept between requests.

use std::collections::HashMap;
use std::time::{Duration, SystemTime};

use ai::api_keys::{ApiKeyManager, CustomEndpoint, CustomEndpointModel, CustomEndpointSchema};
use api::message::tool_call::{FileGlobV2, Grep, ReadFiles, RunShellCommand, Tool};
use api::message::tool_call_result::Result as MessageToolResult;
use api::request::input::tool_call_result::Result as InputToolResult;
use serde_json::{Value, json};
use settings::Setting;
use uuid::Uuid;
use warp_multi_agent_api as api;
use warpui::{AppContext, SingletonEntity};

use crate::ai::predict::custom_endpoint_next_command;
use crate::server::server_api::AIApiError;
use crate::settings::AISettings;

/// Local models answer a whole turn at once and can be slow, so the budget is generous.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(900);
const MAX_OUTPUT_TOKENS: u32 = 4096;
/// Tool output is capped before it reaches the model so one noisy command cannot fill the
/// context window.
const MAX_TOOL_RESULT_CHARS: usize = 20_000;

const SYSTEM_PROMPT: &str = "You are a software engineering agent working inside the user's \
terminal. You can run shell commands, read files, search file contents, and find files by name.

Work in small steps: call a tool, read its result, then decide what to do next. Inspect before \
you change anything, and never run a destructive command unless the user asked for it. Only \
state what you actually did; never invent tool results.

When the task is done, reply with a short summary for the user and no further tool calls.";

/// A model on a user-configured endpoint that can serve Agent Mode turns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalAgentTarget {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

/// Every custom endpoint model that can serve Agent Mode, as `(model config_key, display label)`.
pub fn available_models(app: &AppContext) -> Vec<(String, String)> {
    ApiKeyManager::as_ref(app)
        .custom_endpoints()
        .iter()
        .flat_map(|endpoint| {
            endpoint
                .models
                .iter()
                .filter(|model| {
                    !model.name.trim().is_empty()
                        && !model.config_key.trim().is_empty()
                        && is_usable_endpoint(endpoint)
                        && !custom_endpoint_next_command::is_terllm_model(&model.name)
                })
                .map(|model| {
                    (
                        model.config_key.clone(),
                        format!("{} / {}", endpoint.name, model.display_label()),
                    )
                })
        })
        .collect()
}

/// Resolves the endpoint model to use, preferring the model selected in settings and falling
/// back to the first model of the first usable endpoint.
pub fn resolve(app: &AppContext) -> Option<LocalAgentTarget> {
    let selected = AISettings::as_ref(app)
        .local_agent_model_config_key
        .value()
        .clone();
    let endpoints = ApiKeyManager::as_ref(app).custom_endpoints();

    let target_for = |endpoint: &CustomEndpoint, model: &CustomEndpointModel| LocalAgentTarget {
        base_url: endpoint.url.trim().trim_end_matches('/').to_string(),
        api_key: endpoint.api_key.clone(),
        model: model.name.clone(),
    };
    // terllm answers completions, not chat turns with tool calls, so it can never serve Agent
    // Mode even when it is the selected model.
    let serves_agent_mode = |model: &CustomEndpointModel| {
        !model.name.trim().is_empty()
            && !model.config_key.trim().is_empty()
            && !custom_endpoint_next_command::is_terllm_model(&model.name)
    };

    if !selected.trim().is_empty()
        && let Some(target) = endpoints
            .iter()
            .filter(|endpoint| is_usable_endpoint(endpoint))
            .find_map(|endpoint| {
                endpoint
                    .models
                    .iter()
                    .find(|model| model.config_key == selected && serves_agent_mode(model))
                    .map(|model| target_for(endpoint, model))
            })
    {
        return Some(target);
    }

    endpoints
        .iter()
        .filter(|endpoint| is_usable_endpoint(endpoint))
        .find_map(|endpoint| {
            endpoint
                .models
                .iter()
                .find(|model| serves_agent_mode(model))
                .map(|model| target_for(endpoint, model))
        })
}

/// Tool calling is only implemented for the OpenAI chat-completions protocol, which is the one
/// every OpenAI-compatible local server speaks.
fn is_usable_endpoint(endpoint: &CustomEndpoint) -> bool {
    !endpoint.url.trim().is_empty()
        && endpoint.schema == CustomEndpointSchema::OpenaiChatCompletions
}

/// Answers one multi-agent request with a full turn: init, the client actions that echo the
/// request's inputs and carry the model's reply, and a finished event.
pub async fn generate(
    target: &LocalAgentTarget,
    request: &api::Request,
) -> Result<Vec<api::ResponseEvent>, AIApiError> {
    let turn = Turn::from_request(request);
    let Some(inputs) = user_inputs(request) else {
        return Ok(turn.empty());
    };
    let echoed = echo_input_messages(&turn, inputs);
    if echoed.is_empty() {
        return Ok(turn.empty());
    }

    let messages = openai_messages(request, &echoed);
    let reply = call_model(target, &messages).await?;
    Ok(turn.events(echoed, output_messages(&turn, reply)))
}

/// The identifiers one turn is stamped with.
struct Turn {
    conversation_id: String,
    request_id: String,
    task_id: String,
    /// Whether the root task has to be created before messages can be added to it.
    create_task: bool,
}

impl Turn {
    fn from_request(request: &api::Request) -> Self {
        let conversation_id = request
            .metadata
            .as_ref()
            .map(|metadata| metadata.conversation_id.clone())
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let root_task = request.task_context.as_ref().and_then(|context| {
            context.tasks.iter().find(|task| {
                task.dependencies
                    .as_ref()
                    .is_none_or(|d| d.parent_task_id.is_empty())
            })
        });
        Self {
            conversation_id,
            request_id: Uuid::new_v4().to_string(),
            task_id: root_task
                .map(|task| task.id.clone())
                .unwrap_or_else(|| Uuid::new_v4().to_string()),
            create_task: root_task.is_none(),
        }
    }

    fn message(&self, message: api::message::Message) -> api::Message {
        api::Message {
            id: Uuid::new_v4().to_string(),
            task_id: self.task_id.clone(),
            request_id: self.request_id.clone(),
            timestamp: Some(prost_types::Timestamp::from(SystemTime::now())),
            message: Some(message),
            ..Default::default()
        }
    }

    fn add_messages(&self, messages: Vec<api::Message>) -> api::ClientAction {
        action(api::client_action::Action::AddMessagesToTask(
            api::client_action::AddMessagesToTask {
                task_id: self.task_id.clone(),
                messages,
            },
        ))
    }

    /// A turn that touches nothing in the conversation.
    fn empty(&self) -> Vec<api::ResponseEvent> {
        vec![self.init(), finished()]
    }

    fn events(
        &self,
        echoed: Vec<api::Message>,
        output: Vec<api::Message>,
    ) -> Vec<api::ResponseEvent> {
        let mut actions = Vec::new();
        if self.create_task {
            actions.push(action(api::client_action::Action::CreateTask(
                api::client_action::CreateTask {
                    task: Some(api::Task {
                        id: self.task_id.clone(),
                        ..Default::default()
                    }),
                },
            )));
        }
        actions.push(self.add_messages(echoed));
        if !output.is_empty() {
            actions.push(self.add_messages(output));
        }

        let mut events = vec![self.init()];
        events.push(api::ResponseEvent {
            r#type: Some(api::response_event::Type::ClientActions(
                api::response_event::ClientActions { actions },
            )),
        });
        events.push(finished());
        events
    }

    fn init(&self) -> api::ResponseEvent {
        api::ResponseEvent {
            r#type: Some(api::response_event::Type::Init(
                api::response_event::StreamInit {
                    conversation_id: self.conversation_id.clone(),
                    request_id: self.request_id.clone(),
                    run_id: String::new(),
                },
            )),
        }
    }
}

fn finished() -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api::response_event::Type::Finished(
            api::response_event::StreamFinished {
                reason: Some(api::response_event::stream_finished::Reason::Done(
                    api::response_event::stream_finished::Done {},
                )),
                ..Default::default()
            },
        )),
    }
}

fn action(action: api::client_action::Action) -> api::ClientAction {
    api::ClientAction {
        action: Some(action),
    }
}

/// The user inputs this turn carries, or `None` for input types that belong to warp-server
/// features this backend does not model (canned responses, passive suggestions, code review,
/// environment setup, ...), which end the turn without touching the conversation.
fn user_inputs(request: &api::Request) -> Option<&api::request::input::UserInputs> {
    match request.input.as_ref()?.r#type.as_ref()? {
        api::request::input::Type::UserInputs(inputs) => Some(inputs),
        _ => None,
    }
}

/// The messages warp-server would add to the task for this request's inputs. The client does
/// not persist them itself, so they have to be echoed for later turns to see them.
fn echo_input_messages(turn: &Turn, inputs: &api::request::input::UserInputs) -> Vec<api::Message> {
    inputs
        .inputs
        .iter()
        .filter_map(|input| match input.input.as_ref()? {
            api::request::input::user_inputs::user_input::Input::UserQuery(query) => {
                Some(
                    turn.message(api::message::Message::UserQuery(api::message::UserQuery {
                        query: query.query.clone(),
                        // The input context is rebuilt by the client on every request, so
                        // echoing it into history would only grow the payload.
                        context: None,
                        referenced_attachments: query.referenced_attachments.clone(),
                        mode: query.mode,
                        intended_agent: query.intended_agent,
                        origin: query.origin.clone(),
                        author: query.author.clone(),
                        source_message: query.source_message.clone(),
                    })),
                )
            }
            api::request::input::user_inputs::user_input::Input::ToolCallResult(result) => {
                echo_tool_call_result(turn, result)
            }
            _ => None,
        })
        .collect()
}

fn echo_tool_call_result(
    turn: &Turn,
    result: &api::request::input::ToolCallResult,
) -> Option<api::Message> {
    let tool_call_id = result.tool_call_id.clone();
    let result = match result.result.as_ref()? {
        InputToolResult::RunShellCommand(result) => {
            MessageToolResult::RunShellCommand(result.clone())
        }
        InputToolResult::ReadFiles(result) => MessageToolResult::ReadFiles(result.clone()),
        InputToolResult::Grep(result) => MessageToolResult::Grep(result.clone()),
        InputToolResult::FileGlobV2(result) => MessageToolResult::FileGlobV2(result.clone()),
        InputToolResult::DeniedByHook(result) => MessageToolResult::DeniedByHook(result.clone()),
        // Results for tools this backend never emits cannot arrive; a result it cannot echo
        // is dropped from history rather than stored in a shape the client cannot render.
        _ => return None,
    };
    Some(turn.message(api::message::Message::ToolCallResult(
        api::message::ToolCallResult {
            tool_call_id,
            context: None,
            result: Some(result),
        },
    )))
}

/// The chat messages for this turn: the root task's history followed by the inputs this
/// request carries.
fn openai_messages(request: &api::Request, echoed: &[api::Message]) -> Vec<Value> {
    let history = request
        .task_context
        .as_ref()
        .and_then(|context| {
            context.tasks.iter().find(|task| {
                task.dependencies
                    .as_ref()
                    .is_none_or(|d| d.parent_task_id.is_empty())
            })
        })
        .map(|task| task.messages.as_slice())
        .unwrap_or_default();
    let all: Vec<&api::Message> = history.iter().chain(echoed.iter()).collect();

    let results: HashMap<&str, String> = all
        .iter()
        .filter_map(|message| match message.message.as_ref()? {
            api::message::Message::ToolCallResult(result) => Some((
                result.tool_call_id.as_str(),
                truncate(render_message_result(result.result.as_ref())),
            )),
            _ => None,
        })
        .collect();

    let mut messages = vec![json!({ "role": "system", "content": system_prompt(request) })];
    for message in all {
        match message.message.as_ref() {
            Some(api::message::Message::UserQuery(query)) if !query.query.trim().is_empty() => {
                messages.push(json!({ "role": "user", "content": query.query }));
            }
            Some(api::message::Message::AgentOutput(output)) if !output.text.trim().is_empty() => {
                messages.push(json!({ "role": "assistant", "content": output.text }));
            }
            Some(api::message::Message::ToolCall(call)) => {
                // A call whose result never arrived (the user denied it, or the turn was
                // interrupted) cannot be replayed as a completed tool call.
                let Some(result) = results.get(call.tool_call_id.as_str()) else {
                    continue;
                };
                let Some((name, arguments)) = tool_call_to_openai(call.tool.as_ref()) else {
                    continue;
                };
                messages.push(json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": call.tool_call_id,
                        "type": "function",
                        "function": { "name": name, "arguments": arguments.to_string() },
                    }],
                }));
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call.tool_call_id,
                    "content": result,
                }));
            }
            _ => {}
        }
    }
    messages
}

fn system_prompt(request: &api::Request) -> String {
    let mut prompt = SYSTEM_PROMPT.to_string();
    let Some(context) = request
        .input
        .as_ref()
        .and_then(|input| input.context.as_ref())
    else {
        return prompt;
    };
    if let Some(directory) = &context.directory
        && !directory.pwd.is_empty()
    {
        prompt.push_str(&format!("\nCurrent working directory: {}", directory.pwd));
    }
    if let Some(shell) = &context.shell
        && !shell.name.is_empty()
    {
        prompt.push_str(&format!("\nShell: {}", shell.name));
    }
    if let Some(os) = &context.operating_system
        && !os.platform.is_empty()
    {
        prompt.push_str(&format!("\nOperating system: {}", os.platform));
    }
    prompt
}

async fn call_model(
    target: &LocalAgentTarget,
    messages: &[Value],
) -> Result<ModelReply, AIApiError> {
    let client = reqwest::Client::builder()
        .timeout(REQUEST_TIMEOUT)
        .build()?;
    let url = endpoint_url(&target.base_url, "/chat/completions");
    let body = json!({
        "model": target.model,
        "messages": messages,
        "tools": tool_definitions(),
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "stream": false,
    });

    // Local servers commonly run without credentials, so the auth header is only sent when a
    // key is configured.
    let mut request = client.post(url);
    if !target.api_key.trim().is_empty() {
        request = request.bearer_auth(target.api_key.as_str());
    }
    let response = request.json(&body).send().await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        return Err(AIApiError::ErrorStatus(status, body));
    }

    Ok(parse_model_reply(&serde_json::from_str(&body)?))
}

/// Appends the schema path unless the configured URL already points at it.
fn endpoint_url(base_url: &str, path: &str) -> String {
    if base_url.ends_with(path) {
        base_url.to_string()
    } else {
        format!("{base_url}{path}")
    }
}

/// What the model asked for this turn.
struct ModelReply {
    text: String,
    tool_calls: Vec<ModelToolCall>,
}

struct ModelToolCall {
    name: String,
    arguments: Value,
}

fn parse_model_reply(json: &Value) -> ModelReply {
    let message = json
        .get("choices")
        .and_then(|choices| choices.get(0))
        .and_then(|choice| choice.get("message"));
    ModelReply {
        text: message
            .and_then(|message| message.get("content"))
            .map(content_text)
            .unwrap_or_default(),
        tool_calls: message
            .and_then(|message| message.get("tool_calls"))
            .and_then(Value::as_array)
            .map(|calls| calls.iter().filter_map(parse_tool_call).collect())
            .unwrap_or_default(),
    }
}

fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        // Some OpenAI-compatible providers return content as a list of typed blocks.
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

fn parse_tool_call(call: &Value) -> Option<ModelToolCall> {
    let function = call.get("function")?;
    let name = function.get("name")?.as_str()?.to_string();
    let arguments = match function.get("arguments") {
        Some(Value::String(raw)) => serde_json::from_str(raw).unwrap_or(Value::Null),
        Some(other) => other.clone(),
        None => Value::Null,
    };
    Some(ModelToolCall { name, arguments })
}

/// The messages that carry the model's reply into the task.
fn output_messages(turn: &Turn, reply: ModelReply) -> Vec<api::Message> {
    let mut messages = Vec::new();
    let mut notes = Vec::new();
    if !reply.text.trim().is_empty() {
        messages.push(turn.message(api::message::Message::AgentOutput(
            api::message::AgentOutput { text: reply.text },
        )));
    }
    for call in reply.tool_calls {
        match tool_call_from_openai(&call.name, &call.arguments) {
            Some(tool) => messages.push(turn.message(api::message::Message::ToolCall(
                api::message::ToolCall {
                    // Minted here rather than reusing the model's id: results are matched by
                    // id across the whole conversation, and models reuse ids freely.
                    tool_call_id: Uuid::new_v4().to_string(),
                    tool: Some(tool),
                },
            ))),
            None => notes.push(format!(
                "Ignored an unsupported or malformed tool call: {}",
                call.name
            )),
        }
    }
    if messages.is_empty() {
        notes.push("The model returned an empty response.".to_string());
    }
    if !notes.is_empty() {
        messages.push(turn.message(api::message::Message::AgentOutput(
            api::message::AgentOutput {
                text: notes.join("\n"),
            },
        )));
    }
    messages
}

fn tool_call_from_openai(name: &str, arguments: &Value) -> Option<Tool> {
    match name {
        "run_shell_command" => {
            let command = arguments.get("command")?.as_str()?.trim();
            if command.is_empty() {
                return None;
            }
            let mut is_read_only = arguments
                .get("is_read_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            // A redirect can write anywhere, so the model's read-only claim cannot stand.
            if command.contains('>') {
                is_read_only = false;
            }
            Some(Tool::RunShellCommand(RunShellCommand {
                command: command.to_string(),
                is_read_only,
                uses_pager: false,
                citations: Vec::new(),
                // Anything that is not read-only has to be confirmed by the user.
                is_risky: !is_read_only,
                risk_category: if is_read_only {
                    api::RiskCategory::ReadOnly
                } else {
                    api::RiskCategory::NontrivialLocalChange
                } as i32,
                wait_until_complete_value: None,
            }))
        }
        "read_files" => {
            let files = arguments
                .get("files")?
                .as_array()?
                .iter()
                .filter_map(|file| {
                    let name = file
                        .get("name")
                        .or_else(|| file.get("path"))?
                        .as_str()?
                        .trim();
                    if name.is_empty() {
                        return None;
                    }
                    let line_ranges = match (
                        file.get("start_line").and_then(Value::as_u64),
                        file.get("end_line").and_then(Value::as_u64),
                    ) {
                        (Some(start), Some(end)) => {
                            let start = u32::try_from(start.max(1)).ok()?;
                            let end = u32::try_from(end.max(u64::from(start))).ok()?;
                            vec![api::FileContentLineRange { start, end }]
                        }
                        _ => Vec::new(),
                    };
                    Some(api::message::tool_call::read_files::File {
                        name: name.to_string(),
                        line_ranges,
                    })
                })
                .collect::<Vec<_>>();
            (!files.is_empty()).then_some(Tool::ReadFiles(ReadFiles { files }))
        }
        "grep" => {
            let queries = string_list(arguments.get("queries")?);
            (!queries.is_empty()).then(|| {
                Tool::Grep(Grep {
                    queries,
                    path: arguments
                        .get("path")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                })
            })
        }
        "file_glob_v2" => {
            let patterns = string_list(arguments.get("patterns")?);
            (!patterns.is_empty()).then(|| {
                Tool::FileGlobV2(FileGlobV2 {
                    patterns,
                    search_dir: arguments
                        .get("search_dir")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    max_matches: int_field(arguments, "max_matches"),
                    max_depth: int_field(arguments, "max_depth"),
                    min_depth: int_field(arguments, "min_depth"),
                })
            })
        }
        _ => None,
    }
}

/// The tool call as the model sees it when it is replayed from history.
fn tool_call_to_openai(tool: Option<&Tool>) -> Option<(String, Value)> {
    match tool? {
        Tool::RunShellCommand(call) => Some((
            "run_shell_command".to_string(),
            json!({ "command": call.command, "is_read_only": call.is_read_only }),
        )),
        Tool::ReadFiles(call) => Some((
            "read_files".to_string(),
            json!({
                "files": call.files.iter().map(|file| {
                    let range = file.line_ranges.first();
                    json!({
                        "name": file.name,
                        "start_line": range.map(|range| range.start),
                        "end_line": range.map(|range| range.end),
                    })
                }).collect::<Vec<_>>(),
            }),
        )),
        Tool::Grep(call) => Some((
            "grep".to_string(),
            json!({ "queries": call.queries, "path": call.path }),
        )),
        Tool::FileGlobV2(call) => Some((
            "file_glob_v2".to_string(),
            json!({
                "patterns": call.patterns,
                "search_dir": call.search_dir,
                "max_matches": call.max_matches,
                "max_depth": call.max_depth,
                "min_depth": call.min_depth,
            }),
        )),
        _ => None,
    }
}

fn tool_definitions() -> Vec<Value> {
    vec![
        function(
            "run_shell_command",
            "Run a shell command in the user's terminal and return its output and exit code.",
            json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to run.",
                    },
                    "is_read_only": {
                        "type": "boolean",
                        "description": "True only when the command cannot modify files or system state.",
                    },
                },
                "required": ["command"],
                "additionalProperties": false,
            }),
        ),
        function(
            "read_files",
            "Read text files, optionally limited to a range of lines.",
            json!({
                "type": "object",
                "properties": {
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "description": "Path to the file." },
                                "start_line": { "type": "integer", "description": "First line to read, 1-indexed." },
                                "end_line": { "type": "integer", "description": "Last line to read, inclusive." },
                            },
                            "required": ["name"],
                            "additionalProperties": false,
                        },
                    },
                },
                "required": ["files"],
                "additionalProperties": false,
            }),
        ),
        function(
            "grep",
            "Search file contents for the given patterns and return the matching files and line numbers.",
            json!({
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "The patterns to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file or directory to search. Empty means the working directory.",
                    },
                },
                "required": ["queries"],
                "additionalProperties": false,
            }),
        ),
        function(
            "file_glob_v2",
            "Find files whose names match the given glob patterns.",
            json!({
                "type": "object",
                "properties": {
                    "patterns": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Glob patterns to match file names against.",
                    },
                    "search_dir": {
                        "type": "string",
                        "description": "Relative path of the directory to search. Empty means the working directory.",
                    },
                    "max_matches": { "type": "integer", "description": "Maximum number of matches. Zero means no limit." },
                    "max_depth": { "type": "integer", "description": "Maximum depth to search. Zero means no limit." },
                    "min_depth": { "type": "integer", "description": "Minimum depth to search. Zero means no limit." },
                },
                "required": ["patterns"],
                "additionalProperties": false,
            }),
        ),
    ]
}

fn function(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters },
    })
}

fn string_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn int_field(value: &Value, key: &str) -> i32 {
    value
        .get(key)
        .and_then(Value::as_i64)
        .and_then(|number| i32::try_from(number).ok())
        .unwrap_or_default()
}

fn truncate(text: String) -> String {
    if text.chars().count() <= MAX_TOOL_RESULT_CHARS {
        return text;
    }
    let mut truncated: String = text.chars().take(MAX_TOOL_RESULT_CHARS).collect();
    truncated.push_str("\n… (output truncated)");
    truncated
}

fn render_message_result(result: Option<&MessageToolResult>) -> String {
    match result {
        Some(MessageToolResult::RunShellCommand(result)) => render_run_shell_command(result),
        Some(MessageToolResult::ReadFiles(result)) => render_read_files(result),
        Some(MessageToolResult::Grep(result)) => render_grep(result),
        Some(MessageToolResult::FileGlobV2(result)) => render_file_glob_v2(result),
        Some(MessageToolResult::Cancel(())) => "The tool call was cancelled.".to_string(),
        Some(MessageToolResult::DeniedByHook(result)) => {
            format!("The tool call was denied: {}", result.reason)
        }
        // Results for tools this backend never emits cannot arrive.
        _ => "The tool call produced no result.".to_string(),
    }
}

#[allow(deprecated)]
fn render_run_shell_command(result: &api::RunShellCommandResult) -> String {
    match &result.result {
        Some(api::run_shell_command_result::Result::CommandFinished(finished)) => {
            format!("exit code: {}\n{}", finished.exit_code, finished.output)
        }
        Some(api::run_shell_command_result::Result::LongRunningCommandSnapshot(snapshot)) => {
            format!("The command is still running.\n{}", snapshot.output)
        }
        Some(api::run_shell_command_result::Result::PermissionDenied(_)) => {
            "The user denied permission to run this command.".to_string()
        }
        Some(api::run_shell_command_result::Result::TerminalBusy(busy)) => {
            format!(
                "The terminal is busy running command {}.",
                busy.running_command_id
            )
        }
        None => format!("exit code: {}\n{}", result.exit_code, result.output),
    }
}

fn render_read_files(result: &api::ReadFilesResult) -> String {
    match &result.result {
        Some(api::read_files_result::Result::TextFilesSuccess(success)) => {
            let files = success
                .files
                .iter()
                .map(|file| format!("== {} ==\n{}", file.file_path, file.content))
                .collect::<Vec<_>>();
            let failed = success
                .failed_reads
                .iter()
                .map(|read| format!("Could not read {}: {}", read.path, read.message))
                .collect::<Vec<_>>();
            render_sections(files, failed)
        }
        Some(api::read_files_result::Result::AnyFilesSuccess(success)) => {
            let files = success
                .files
                .iter()
                .map(|file| match &file.content {
                    Some(api::any_file_content::Content::TextContent(text)) => {
                        format!("== {} ==\n{}", text.file_path, text.content)
                    }
                    Some(api::any_file_content::Content::BinaryContent(binary)) => {
                        format!("== {} ==\n[binary file]", binary.file_path)
                    }
                    None => "[empty file]".to_string(),
                })
                .collect::<Vec<_>>();
            let failed = success
                .failed_reads
                .iter()
                .map(|read| format!("Could not read {}: {}", read.path, read.message))
                .collect::<Vec<_>>();
            render_sections(files, failed)
        }
        Some(api::read_files_result::Result::Error(error)) => {
            format!("Failed to read files: {}", error.message)
        }
        None => "Failed to read files.".to_string(),
    }
}

fn render_sections(sections: Vec<String>, failures: Vec<String>) -> String {
    let mut rendered = sections.join("\n\n");
    if !failures.is_empty() {
        if !rendered.is_empty() {
            rendered.push_str("\n\n");
        }
        rendered.push_str(&failures.join("\n"));
    }
    rendered
}

fn render_grep(result: &api::GrepResult) -> String {
    match &result.result {
        Some(api::grep_result::Result::Success(success)) => {
            let matches = success
                .matched_files
                .iter()
                .map(|file| {
                    let lines = file
                        .matched_lines
                        .iter()
                        .map(|line| line.line_number.to_string())
                        .collect::<Vec<_>>();
                    format!("{}: lines {}", file.file_path, lines.join(", "))
                })
                .collect::<Vec<_>>();
            if matches.is_empty() {
                "No matches.".to_string()
            } else {
                matches.join("\n")
            }
        }
        Some(api::grep_result::Result::Error(error)) => format!("Search failed: {}", error.message),
        None => "Search failed.".to_string(),
    }
}

fn render_file_glob_v2(result: &api::FileGlobV2Result) -> String {
    match &result.result {
        Some(api::file_glob_v2_result::Result::Success(success)) => {
            let mut rendered = if success.matched_files.is_empty() {
                "No matching files.".to_string()
            } else {
                success
                    .matched_files
                    .iter()
                    .map(|file| file.file_path.clone())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            if !success.warnings.is_empty() {
                rendered.push_str(&format!("\nWarnings: {}", success.warnings));
            }
            rendered
        }
        Some(api::file_glob_v2_result::Result::Error(error)) => {
            format!("File search failed: {}", error.message)
        }
        None => "File search failed.".to_string(),
    }
}

#[cfg(test)]
#[path = "local_agent_tests.rs"]
mod tests;
