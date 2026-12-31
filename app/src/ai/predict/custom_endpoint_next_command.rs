//! Next Command (intelligent autosuggestion) requests served by a user-configured custom
//! inference endpoint instead of warp-server.
//!
//! The endpoint, its API key, and its models are the ones already configured under
//! Settings → Warp Agent → Custom Inference; this module only builds the prompt and speaks
//! the endpoint's protocol.

use std::time::Duration;

use ai::api_keys::{ApiKeyManager, CustomEndpoint, CustomEndpointSchema};
use serde::Deserialize;
use serde_json::{Value, json};
use settings::Setting;
use warpui::{AppContext, SingletonEntity};

use super::generate_ai_input_suggestions::{
    GenerateAIInputSuggestionsRequest, GenerateAIInputSuggestionsResponseV2,
};
use crate::server::server_api::AIApiError;
use crate::settings::AISettings;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
/// Reasoning models spend part of this budget on `reasoning_content` before they answer, so
/// it has to leave room for both.
const MAX_OUTPUT_TOKENS: u32 = 2048;

/// terllm is a completion model trained on shell sessions: it continues the typed command
/// instead of answering a chat prompt, so it gets its own request and reply handling.
const TERLLM_MODEL_MARKER: &str = "terllm";
const TERLLM_N_PREDICT: u32 = 24;
const TERLLM_CONFIDENCE: f64 = 0.8;
const TERLLM_CONFIDENCE_EMPTY_INPUT: f64 = 0.4;
/// Limits of terllm's training format (`cpp/core/render.hpp`).
const TERLLM_MAX_CANDS: usize = 3;
const TERLLM_CAND_CHARS: usize = 160;
const TERLLM_HIST: usize = 6;
const TERLLM_LS_MAX: usize = 30;
const TERLLM_LISTING_MAX: usize = 40;

const SYSTEM_PROMPT: &str = "You predict the next shell command a developer will run in a terminal.
You are given the recent terminal blocks, similar commands from the user's history, and optionally a prefix the user has already typed.
Reply with the single most likely next command and nothing else: no explanation, no markdown, no code fences, no quotes, no leading prompt characters, and a single line.
If a prefix is given, the command must start with that prefix exactly.
If you cannot predict a useful command, reply with an empty string.";

/// A concrete model on a user-configured endpoint that can serve Next Command requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomNextCommandTarget {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub schema: CustomEndpointSchema,
}

/// Every custom endpoint model that can serve Next Command requests, as
/// `(model config_key, display label)`.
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

/// Whether Next Command requests should be served by a custom endpoint right now.
pub fn is_enabled(app: &AppContext) -> bool {
    *AISettings::as_ref(app).next_command_custom_provider_enabled && resolve(app).is_some()
}

/// Resolves the endpoint model to use, preferring the model selected in settings and
/// falling back to the first model of the first usable endpoint.
pub fn resolve(app: &AppContext) -> Option<CustomNextCommandTarget> {
    let selected = AISettings::as_ref(app)
        .next_command_custom_model_config_key
        .value()
        .clone();
    let endpoints = ApiKeyManager::as_ref(app).custom_endpoints();

    let target_for = |endpoint: &CustomEndpoint, model: &ai::api_keys::CustomEndpointModel| {
        CustomNextCommandTarget {
            base_url: endpoint.url.trim().trim_end_matches('/').to_string(),
            api_key: endpoint.api_key.clone(),
            model: model.name.clone(),
            schema: endpoint.schema,
        }
    };

    if !selected.trim().is_empty()
        && let Some(target) =
            endpoints
                .iter()
                .filter(|e| is_usable_endpoint(e))
                .find_map(|endpoint| {
                    endpoint
                        .models
                        .iter()
                        .find(|model| model.config_key == selected)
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
                .find(|model| !model.name.trim().is_empty() && !model.config_key.trim().is_empty())
                .map(|model| target_for(endpoint, model))
        })
}

fn is_usable_endpoint(endpoint: &CustomEndpoint) -> bool {
    !endpoint.url.trim().is_empty()
}

/// Asks the endpoint for the next command. An empty `most_likely_action` means the model
/// produced nothing usable.
pub async fn generate(
    target: &CustomNextCommandTarget,
    request: &GenerateAIInputSuggestionsRequest,
) -> Result<GenerateAIInputSuggestionsResponseV2, AIApiError> {
    let client = reqwest::Client::builder()
        .timeout(REQUEST_TIMEOUT)
        .build()?;
    generate_with_client(&client, target, request).await
}

pub(crate) async fn generate_with_client(
    client: &reqwest::Client,
    target: &CustomNextCommandTarget,
    request: &GenerateAIInputSuggestionsRequest,
) -> Result<GenerateAIInputSuggestionsResponseV2, AIApiError> {
    if is_terllm_model(&target.model) {
        return generate_terllm(client, target, request).await;
    }

    let (system, user) = build_prompt(request);
    let base_url = target.base_url.trim().trim_end_matches('/');

    let (url, body) = match target.schema {
        CustomEndpointSchema::OpenaiChatCompletions => (
            endpoint_url(base_url, "/chat/completions"),
            json!({
                "model": target.model,
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user },
                ],
                "temperature": 0,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "stream": false,
            }),
        ),
        CustomEndpointSchema::OpenaiResponses => (
            endpoint_url(base_url, "/responses"),
            json!({
                "model": target.model,
                "instructions": system,
                "input": user,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "stream": false,
            }),
        ),
        CustomEndpointSchema::AnthropicMessages => (
            endpoint_url(base_url, "/messages"),
            json!({
                "model": target.model,
                "system": system,
                "messages": [{ "role": "user", "content": user }],
                "max_tokens": MAX_OUTPUT_TOKENS,
            }),
        ),
    };

    // Local servers commonly run without credentials, so the auth header is only sent when a
    // key is configured.
    let has_key = !target.api_key.trim().is_empty();
    let mut request_builder = client.post(url);
    request_builder = match target.schema {
        CustomEndpointSchema::AnthropicMessages => {
            let builder = request_builder.header("anthropic-version", "2023-06-01");
            if has_key {
                builder.header("x-api-key", target.api_key.as_str())
            } else {
                builder
            }
        }
        _ if has_key => request_builder.bearer_auth(target.api_key.as_str()),
        _ => request_builder,
    };

    let response = request_builder.json(&body).send().await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        return Err(AIApiError::ErrorStatus(status, body));
    }

    let json: Value = serde_json::from_str(&body)?;
    let text = extract_text(target.schema, &json);
    let command = text
        .as_deref()
        .and_then(|text| parse_command(text, request.prefix.as_deref()));

    Ok(match command {
        Some(command) => GenerateAIInputSuggestionsResponseV2 {
            commands: vec![command.clone()],
            ai_queries: vec![],
            most_likely_action: command,
        },
        None => GenerateAIInputSuggestionsResponseV2::default(),
    })
}

fn build_prompt(request: &GenerateAIInputSuggestionsRequest) -> (String, String) {
    let mut user = String::new();

    if let Some(system_context) = request
        .system_context
        .as_deref()
        .filter(|c| !c.trim().is_empty())
    {
        user.push_str("Environment:\n");
        user.push_str(system_context);
        user.push_str("\n\n");
    }

    if !request.context_messages.is_empty() {
        user.push_str("Recent terminal blocks (JSON, oldest first):\n");
        user.push_str(&request.context_messages.join("\n"));
        user.push_str("\n\n");
    }

    if !request.history_context.trim().is_empty() {
        user.push_str("Similar commands from the user's history:\n");
        user.push_str(&request.history_context);
        user.push_str("\n\n");
    }

    if let Some(block_context) = &request.block_context
        && let Ok(block_context) = serde_json::to_string(block_context)
    {
        user.push_str("The block that just completed (JSON):\n");
        user.push_str(&block_context);
        user.push_str("\n\n");
    }

    if !request.rejected_suggestions.is_empty() {
        user.push_str("Suggestions the user already rejected:\n");
        user.push_str(&request.rejected_suggestions.join("\n"));
        user.push_str("\n\n");
    }

    match request.prefix.as_deref().filter(|p| !p.is_empty()) {
        Some(prefix) => {
            user.push_str(
                "The user has already typed the prefix below. The command must start with it \
                 exactly:\n",
            );
            user.push_str(prefix);
        }
        None => user.push_str("The terminal input is currently empty."),
    }
    user.push_str("\n\nReply with the single next shell command only.");

    (SYSTEM_PROMPT.to_string(), user)
}

/// Appends the schema path unless the configured URL already points at it.
fn endpoint_url(base_url: &str, path: &str) -> String {
    if base_url.ends_with(path) {
        base_url.to_string()
    } else {
        format!("{base_url}{path}")
    }
}

fn extract_text(schema: CustomEndpointSchema, json: &Value) -> Option<String> {
    match schema {
        CustomEndpointSchema::OpenaiChatCompletions => {
            let message = json.get("choices")?.get(0)?.get("message")?;
            match message.get("content") {
                Some(Value::String(content)) => Some(content.clone()),
                // Some OpenAI-compatible providers return content as a list of typed blocks.
                Some(Value::Array(blocks)) => blocks
                    .iter()
                    .filter_map(|block| block.get("text").and_then(Value::as_str))
                    .collect::<String>()
                    .into_non_empty(),
                _ => None,
            }
        }
        CustomEndpointSchema::OpenaiResponses => json
            .get("output_text")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                json.get("output")?
                    .as_array()?
                    .iter()
                    .flat_map(|item| {
                        item.get("content")
                            .and_then(Value::as_array)
                            .into_iter()
                            .flatten()
                    })
                    .filter_map(|content| content.get("text").and_then(Value::as_str))
                    .collect::<String>()
                    .into_non_empty()
            }),
        CustomEndpointSchema::AnthropicMessages => json
            .get("content")?
            .as_array()?
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<String>()
            .into_non_empty(),
    }
}

trait IntoNonEmpty {
    fn into_non_empty(self) -> Option<String>;
}

impl IntoNonEmpty for String {
    fn into_non_empty(self) -> Option<String> {
        (!self.trim().is_empty()).then_some(self)
    }
}

/// Turns a model reply into a single command, or `None` when the reply is unusable.
fn parse_command(text: &str, prefix: Option<&str>) -> Option<String> {
    let mut candidate = text.trim();
    if let Some(rest) = candidate.strip_prefix("```") {
        let rest = rest.split_once('\n').map_or(rest, |(_, rest)| rest);
        candidate = rest.split("```").next().unwrap_or(rest).trim();
    }

    let line = candidate
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let line = line
        .strip_prefix("$ ")
        .or_else(|| line.strip_prefix("> "))
        .unwrap_or(line)
        .trim();

    // A model that answers with JSON instead of a command is not usable here.
    if line.is_empty() || line.starts_with('{') {
        return None;
    }
    if let Some(prefix) = prefix
        && !line.starts_with(prefix)
    {
        return None;
    }
    Some(line.to_string())
}

/// Whether `model` is served by terllm, which speaks the completion protocol instead of a
/// chat schema. Matching on the model name keeps every other endpoint untouched.
pub(crate) fn is_terllm_model(model: &str) -> bool {
    model.to_ascii_lowercase().contains(TERLLM_MODEL_MARKER)
}

async fn generate_terllm(
    client: &reqwest::Client,
    target: &CustomNextCommandTarget,
    request: &GenerateAIInputSuggestionsRequest,
) -> Result<GenerateAIInputSuggestionsResponseV2, AIApiError> {
    let typed = request.prefix.as_deref().unwrap_or_default();
    let base_url = target.base_url.trim().trim_end_matches('/');
    let url = endpoint_url(base_url, "/completion");
    let prompt = build_terllm_prompt(request, typed);
    let body = json!({
        "prompt": prompt,
        "n_predict": TERLLM_N_PREDICT,
        "temperature": 0,
        "stop": ["<|end|>", "\n"],
        "cache_prompt": true,
        "n_probs": 1,
    });

    let mut request_builder = client.post(url);
    if !target.api_key.trim().is_empty() {
        request_builder = request_builder.bearer_auth(target.api_key.as_str());
    }

    let response = request_builder.json(&body).send().await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        return Err(AIApiError::ErrorStatus(status, body));
    }

    let json: Value = serde_json::from_str(&body)?;
    let confidence = terllm_confidence(typed);
    let continuation = terllm_continuation(&json, confidence, typed.is_empty());
    let command = terllm_command(typed, &continuation);

    Ok(match command {
        Some(command) => GenerateAIInputSuggestionsResponseV2 {
            commands: vec![command.clone()],
            ai_queries: vec![],
            most_likely_action: command,
        },
        None => GenerateAIInputSuggestionsResponseV2::default(),
    })
}

/// One command the model has already seen in this session.
struct TerllmStep {
    cmd: String,
    exit: i64,
}

#[derive(Deserialize)]
struct TerllmContextMessage {
    input: String,
    #[serde(default)]
    context: Option<TerllmCommandContext>,
}

#[derive(Deserialize)]
struct TerllmCommandContext {
    #[serde(default)]
    pwd: Option<String>,
    #[serde(default)]
    git_branch: Option<String>,
    #[serde(default)]
    exit_code: i64,
}

#[derive(Deserialize)]
struct TerllmHistoryEntry {
    command: String,
}

/// The prompt terllm was trained on: the session context, the history candidates for the typed
/// prefix, and the typed text itself. The model answers with the continuation only.
fn build_terllm_prompt(request: &GenerateAIInputSuggestionsRequest, typed: &str) -> String {
    let mut prompt = terllm_context(request);
    let cands = terllm_history_cands(&terllm_history(request), typed);
    if !cands.is_empty() {
        prompt.push_str("<|cand|>");
        prompt.push_str(&cands.join("\n"));
    }
    // The `<|fs|>` block needs the shell's PATH and completion view, which the client does not
    // have, and models trained with it also answer without it.
    prompt.push_str("<|cmd|>");
    prompt.push_str(typed);
    prompt
}

fn terllm_context(request: &GenerateAIInputSuggestionsRequest) -> String {
    let last_message = request
        .context_messages
        .last()
        .and_then(|message| serde_json::from_str::<TerllmContextMessage>(message).ok());
    let last_context = last_message
        .as_ref()
        .and_then(|message| message.context.as_ref());
    let cwd = last_context
        .and_then(|context| context.pwd.clone())
        .or_else(|| {
            request
                .block_context
                .as_ref()
                .and_then(|block| block.pwd.clone())
        })
        .unwrap_or_default();
    let git_branch = last_context
        .and_then(|context| context.git_branch.clone())
        .or_else(|| {
            request
                .block_context
                .as_ref()
                .and_then(|block| block.git_branch.clone())
        })
        .filter(|branch| !branch.trim().is_empty());

    let names = terllm_listing(&cwd);
    let mut ls = names
        .iter()
        .take(TERLLM_LS_MAX)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    if names.len() > TERLLM_LS_MAX {
        ls.push_str(" …");
    }
    // Upstream and dirty files are not part of the request, so the training format's placeholders
    // for them stay empty.
    let git = git_branch
        .map(|branch| format!("{branch} -> - | "))
        .unwrap_or_default();

    let hist = terllm_steps(request)
        .iter()
        .rev()
        .take(TERLLM_HIST)
        .rev()
        .map(|step| match step.exit {
            0 => format!("$ {}", step.cmd),
            exit => format!("$ {}  # exit {exit}", step.cmd),
        })
        .collect::<Vec<_>>()
        .join("\n");

    // The daemon's interactive path passes no command output, and the client only has the
    // combined output of a block, so `<|out|>`/`<|err|>` are left out.
    format!(
        "<|cwd|>{}<|ls|>{ls}<|git|>{git}<|env|>\n<|hist|>{hist}",
        terllm_cwd(&cwd)
    )
}

fn terllm_steps(request: &GenerateAIInputSuggestionsRequest) -> Vec<TerllmStep> {
    request
        .context_messages
        .iter()
        .filter_map(|message| {
            let message: TerllmContextMessage = serde_json::from_str(message).ok()?;
            let cmd = message.input.trim();
            // The model was trained on single-line commands.
            if cmd.is_empty() || cmd.contains('\n') {
                return None;
            }
            Some(TerllmStep {
                cmd: cmd.to_string(),
                exit: message.context.map_or(0, |context| context.exit_code),
            })
        })
        .collect()
}

fn terllm_history(request: &GenerateAIInputSuggestionsRequest) -> Vec<String> {
    request
        .history_context
        .lines()
        .filter_map(|line| serde_json::from_str::<TerllmHistoryEntry>(line).ok())
        .map(|entry| entry.command)
        .filter(|command| !command.trim().is_empty())
        .collect()
}

/// History entries that continue the typed prefix, newest first.
fn terllm_history_cands(history: &[String], typed: &str) -> Vec<String> {
    if typed.is_empty() {
        return Vec::new();
    }
    let mut cands: Vec<String> = Vec::new();
    for command in history.iter().rev() {
        if command.starts_with(typed)
            && command != typed
            && command.chars().count() <= TERLLM_CAND_CHARS
            && !cands.contains(command)
        {
            cands.push(command.clone());
            if cands.len() == TERLLM_MAX_CANDS {
                break;
            }
        }
    }
    cands
}

/// The directory entries the model sees, in the `ls -A` order of terllm's training data.
fn terllm_listing(cwd: &str) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(cwd) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort_by(|a, b| terllm_name_less(a, b));
    names.truncate(TERLLM_LISTING_MAX);
    names
}

fn terllm_name_less(a: &str, b: &str) -> std::cmp::Ordering {
    let key = |name: &str| {
        name.to_ascii_lowercase()
            .trim_start_matches('.')
            .to_string()
    };
    key(a).cmp(&key(b)).then_with(|| a.cmp(b))
}

fn terllm_cwd(cwd: &str) -> String {
    let Ok(home) = std::env::var("HOME") else {
        return cwd.to_string();
    };
    if home.is_empty() || !(cwd == home || cwd.starts_with(&format!("{home}/"))) {
        return cwd.to_string();
    }
    format!("~{}", &cwd[home.len()..])
}

/// The probability a token needs to be kept. With nothing typed the model has to come up with a
/// whole command, and its tokens rarely reach the strict threshold, so the empty input accepts a
/// lower one.
fn terllm_confidence(typed: &str) -> f64 {
    if typed.is_empty() {
        TERLLM_CONFIDENCE_EMPTY_INPUT
    } else {
        TERLLM_CONFIDENCE
    }
}

/// The longest prefix of the completion whose tokens are all confident, cut at a word boundary.
/// With nothing typed the model spreads its first token over several plausible commands, so that
/// token is taken as is and only the ones after it are held to `confidence`.
fn terllm_continuation(json: &Value, confidence: f64, always_take_first_token: bool) -> String {
    let Some(probabilities) = json
        .get("completion_probabilities")
        .and_then(Value::as_array)
    else {
        return String::new();
    };
    let mut text = String::new();
    for entry in probabilities {
        let Some(token) = entry.get("token").and_then(Value::as_str) else {
            continue;
        };
        if token.is_empty() || token.starts_with("<|") {
            break;
        }
        let probability = entry
            .get("prob")
            .and_then(Value::as_f64)
            .or_else(|| entry.get("logprob").and_then(Value::as_f64).map(f64::exp))
            .unwrap_or_default();
        if probability < confidence && !(always_take_first_token && text.is_empty()) {
            if !text.is_empty() && !text.ends_with(' ') && !token.starts_with(' ') {
                text.truncate(text.rfind(' ').map_or(0, |index| index + 1));
            }
            break;
        }
        text.push_str(token);
    }
    text
}

/// The typed text plus the continuation, or `None` when the model added nothing usable.
fn terllm_command(typed: &str, continuation: &str) -> Option<String> {
    if continuation.contains('\n') {
        return None;
    }
    let continuation = continuation.trim_end();
    (!continuation.trim().is_empty()).then(|| format!("{typed}{continuation}"))
}

#[cfg(test)]
#[path = "custom_endpoint_next_command_tests.rs"]
mod tests;
