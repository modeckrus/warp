use api::message::tool_call_result::Result as MessageToolResult;
use api::request::input::user_inputs::user_input::Input as UserInputKind;
use serde_json::json;
use warp_multi_agent_api as api;

use super::*;

fn request_with(input: api::request::input::Type, tasks: Vec<api::Task>) -> api::Request {
    api::Request {
        task_context: Some(api::request::TaskContext { tasks }),
        input: Some(api::request::Input {
            context: None,
            r#type: Some(input),
        }),
        metadata: Some(api::request::Metadata {
            conversation_id: "conversation".to_string(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn user_inputs_type(inputs: Vec<UserInputKind>) -> api::request::input::Type {
    api::request::input::Type::UserInputs(api::request::input::UserInputs {
        inputs: inputs
            .into_iter()
            .map(|input| api::request::input::user_inputs::UserInput { input: Some(input) })
            .collect(),
    })
}

fn user_query(query: &str) -> UserInputKind {
    UserInputKind::UserQuery(api::request::input::UserQuery {
        query: query.to_string(),
        ..Default::default()
    })
}

fn message(message: api::message::Message) -> api::Message {
    api::Message {
        id: Uuid::new_v4().to_string(),
        message: Some(message),
        ..Default::default()
    }
}

fn tool_call(tool_call_id: &str, tool: Tool) -> api::message::Message {
    api::message::Message::ToolCall(api::message::ToolCall {
        tool_call_id: tool_call_id.to_string(),
        tool: Some(tool),
    })
}

fn client_actions(events: &[api::ResponseEvent]) -> Vec<api::ClientAction> {
    events
        .iter()
        .find_map(|event| match &event.r#type {
            Some(api::response_event::Type::ClientActions(actions)) => {
                Some(actions.actions.clone())
            }
            _ => None,
        })
        .expect("a client actions event")
}

#[test]
fn first_turn_creates_the_root_task_and_echoes_the_query() {
    let request = request_with(
        user_inputs_type(vec![user_query("how many files?")]),
        vec![],
    );
    let turn = Turn::from_request(&request);
    assert!(turn.create_task);
    assert_eq!(turn.conversation_id, "conversation");

    let echoed = echo_input_messages(&turn, user_inputs(&request).expect("user inputs"));
    let events = turn.events(echoed, vec![]);
    assert_eq!(events.len(), 3);
    assert!(matches!(
        events[0].r#type,
        Some(api::response_event::Type::Init(_))
    ));
    assert!(matches!(
        events[2].r#type,
        Some(api::response_event::Type::Finished(_))
    ));

    let actions = client_actions(&events);
    assert_eq!(actions.len(), 2);
    let Some(api::client_action::Action::CreateTask(create)) = &actions[0].action else {
        panic!("expected a create task action, got {:?}", actions[0]);
    };
    assert_eq!(create.task.as_ref().expect("a task").id, turn.task_id);
    let Some(api::client_action::Action::AddMessagesToTask(add)) = &actions[1].action else {
        panic!("expected an add messages action, got {:?}", actions[1]);
    };
    assert_eq!(add.task_id, turn.task_id);
    assert_eq!(add.messages.len(), 1);
    assert!(matches!(
        &add.messages[0].message,
        Some(api::message::Message::UserQuery(query)) if query.query == "how many files?"
    ));
}

#[test]
fn input_types_this_backend_does_not_model_end_the_turn() {
    let request = request_with(
        api::request::input::Type::ResumeConversation(api::request::input::ResumeConversation {}),
        vec![],
    );
    let turn = Turn::from_request(&request);

    assert!(user_inputs(&request).is_none());
    assert_eq!(turn.empty().len(), 2);
    assert!(matches!(
        turn.empty()[1].r#type,
        Some(api::response_event::Type::Finished(_))
    ));
}

#[test]
fn a_follow_up_turn_reuses_the_existing_root_task() {
    let task = api::Task {
        id: "root".to_string(),
        messages: vec![message(api::message::Message::AgentOutput(
            api::message::AgentOutput {
                text: "done".to_string(),
            },
        ))],
        ..Default::default()
    };
    let request = request_with(user_inputs_type(vec![user_query("thanks")]), vec![task]);
    let turn = Turn::from_request(&request);

    assert!(!turn.create_task);
    assert_eq!(turn.task_id, "root");
    let actions = client_actions(&turn.events(
        echo_input_messages(&turn, user_inputs(&request).expect("user inputs")),
        vec![],
    ));
    assert_eq!(actions.len(), 1);
}

#[allow(deprecated)]
fn shell_result(output: &str, exit_code: i32) -> api::RunShellCommandResult {
    api::RunShellCommandResult {
        command: "ls".to_string(),
        output: output.to_string(),
        exit_code,
        result: Some(api::run_shell_command_result::Result::CommandFinished(
            api::ShellCommandFinished {
                output: output.to_string(),
                exit_code,
                command_id: "command".to_string(),
                start_ts: None,
                finish_ts: None,
            },
        )),
    }
}

#[test]
fn history_replays_a_tool_call_with_its_result() {
    let task = api::Task {
        id: "root".to_string(),
        messages: vec![
            message(api::message::Message::UserQuery(api::message::UserQuery {
                query: "how many files?".to_string(),
                ..Default::default()
            })),
            message(tool_call(
                "call-1",
                Tool::RunShellCommand(RunShellCommand {
                    command: "ls | wc -l".to_string(),
                    ..Default::default()
                }),
            )),
            message(api::message::Message::ToolCallResult(
                api::message::ToolCallResult {
                    tool_call_id: "call-1".to_string(),
                    context: None,
                    result: Some(MessageToolResult::RunShellCommand(shell_result("3", 0))),
                },
            )),
        ],
        ..Default::default()
    };
    let request = request_with(user_inputs_type(vec![user_query("and now?")]), vec![task]);
    let turn = Turn::from_request(&request);
    let echoed = echo_input_messages(&turn, user_inputs(&request).expect("user inputs"));

    let messages = openai_messages(&request, &echoed);
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().expect("a role"))
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
    assert_eq!(
        messages[2]["tool_calls"][0]["function"]["name"],
        "run_shell_command"
    );
    assert_eq!(messages[3]["tool_call_id"], "call-1");
    assert_eq!(messages[3]["content"], "exit code: 0\n3");
    assert_eq!(messages[4]["content"], "and now?");
}

#[test]
fn a_tool_call_whose_result_never_arrived_is_not_replayed() {
    let task = api::Task {
        id: "root".to_string(),
        messages: vec![message(tool_call(
            "call-1",
            Tool::RunShellCommand(RunShellCommand {
                command: "rm -rf build".to_string(),
                ..Default::default()
            }),
        ))],
        ..Default::default()
    };
    let request = request_with(user_inputs_type(vec![user_query("go on")]), vec![task]);
    let turn = Turn::from_request(&request);
    let echoed = echo_input_messages(&turn, user_inputs(&request).expect("user inputs"));

    let messages = openai_messages(&request, &echoed);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1]["content"], "go on");
}

#[test]
fn an_echoed_tool_result_is_visible_to_the_model() {
    let request = request_with(
        user_inputs_type(vec![UserInputKind::ToolCallResult(
            api::request::input::ToolCallResult {
                tool_call_id: "call-1".to_string(),
                result: Some(InputToolResult::RunShellCommand(shell_result("3", 0))),
            },
        )]),
        vec![api::Task {
            id: "root".to_string(),
            messages: vec![message(tool_call(
                "call-1",
                Tool::RunShellCommand(RunShellCommand {
                    command: "ls".to_string(),
                    ..Default::default()
                }),
            ))],
            ..Default::default()
        }],
    );
    let turn = Turn::from_request(&request);
    let echoed = echo_input_messages(&turn, user_inputs(&request).expect("user inputs"));
    assert_eq!(echoed.len(), 1);
    let Some(api::message::Message::ToolCallResult(result)) = &echoed[0].message else {
        panic!("expected a tool call result, got {:?}", echoed[0]);
    };
    assert_eq!(result.tool_call_id, "call-1");

    let messages = openai_messages(&request, &echoed);
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[2]["role"], "tool");
    assert_eq!(messages[2]["content"], "exit code: 0\n3");
}

#[test]
fn a_redirect_never_counts_as_read_only() {
    let Some(Tool::RunShellCommand(call)) = tool_call_from_openai(
        "run_shell_command",
        &json!({ "command": "cat a > b", "is_read_only": true }),
    ) else {
        panic!("expected a shell command");
    };
    assert!(!call.is_read_only);
    assert!(call.is_risky);
}

#[test]
fn a_read_only_command_is_marked_as_such() {
    let Some(Tool::RunShellCommand(call)) = tool_call_from_openai(
        "run_shell_command",
        &json!({ "command": "ls", "is_read_only": true }),
    ) else {
        panic!("expected a shell command");
    };
    assert!(call.is_read_only);
    assert!(!call.is_risky);
    assert_eq!(call.risk_category, api::RiskCategory::ReadOnly as i32);
}

#[test]
fn unusable_tool_calls_are_rejected() {
    assert!(tool_call_from_openai("run_shell_command", &json!({ "command": "  " })).is_none());
    assert!(tool_call_from_openai("read_files", &json!({ "files": [] })).is_none());
    assert!(tool_call_from_openai("grep", &json!({ "queries": [] })).is_none());
    assert!(tool_call_from_openai("delete_everything", &json!({})).is_none());
}

#[test]
fn read_files_keeps_the_requested_line_range() {
    let Some(Tool::ReadFiles(call)) = tool_call_from_openai(
        "read_files",
        &json!({ "files": [{ "name": "a.rs", "start_line": 2, "end_line": 5 }] }),
    ) else {
        panic!("expected a read files call");
    };
    assert_eq!(call.files.len(), 1);
    assert_eq!(call.files[0].name, "a.rs");
    assert_eq!(call.files[0].line_ranges[0].start, 2);
    assert_eq!(call.files[0].line_ranges[0].end, 5);
}

#[test]
fn a_model_reply_is_parsed_into_text_and_tool_calls() {
    let reply = parse_model_reply(&json!({
        "choices": [{
            "message": {
                "content": "looking",
                "tool_calls": [{
                    "id": "call-1",
                    "function": {
                        "name": "grep",
                        "arguments": "{\"queries\":[\"foo\"],\"path\":\"src\"}",
                    },
                }],
            },
        }],
    }));

    assert_eq!(reply.text, "looking");
    assert_eq!(reply.tool_calls.len(), 1);
    assert_eq!(reply.tool_calls[0].name, "grep");
    assert_eq!(reply.tool_calls[0].arguments["path"], "src");
}

#[test]
fn an_unsupported_tool_call_becomes_a_note() {
    let request = request_with(user_inputs_type(vec![user_query("go")]), vec![]);
    let turn = Turn::from_request(&request);
    let messages = output_messages(
        &turn,
        ModelReply {
            text: String::new(),
            tool_calls: vec![ModelToolCall {
                name: "delete_everything".to_string(),
                arguments: Value::Null,
            }],
        },
    );

    assert_eq!(messages.len(), 1);
    let Some(api::message::Message::AgentOutput(output)) = &messages[0].message else {
        panic!("expected an agent output, got {:?}", messages[0]);
    };
    assert!(output.text.contains("delete_everything"));
}

#[test]
fn an_empty_model_reply_is_reported_to_the_user() {
    let request = request_with(user_inputs_type(vec![user_query("go")]), vec![]);
    let turn = Turn::from_request(&request);
    let messages = output_messages(
        &turn,
        ModelReply {
            text: String::new(),
            tool_calls: Vec::new(),
        },
    );

    assert_eq!(messages.len(), 1);
    let Some(api::message::Message::AgentOutput(output)) = &messages[0].message else {
        panic!("expected an agent output, got {:?}", messages[0]);
    };
    assert!(output.text.contains("empty response"));
}

#[test]
fn a_denied_command_is_reported_to_the_model() {
    let text = render_message_result(Some(&MessageToolResult::RunShellCommand(
        api::RunShellCommandResult {
            result: Some(api::run_shell_command_result::Result::PermissionDenied(
                api::PermissionDenied { reason: None },
            )),
            ..Default::default()
        },
    )));

    assert!(text.contains("denied"));
}

#[test]
fn tool_output_is_truncated_before_it_reaches_the_model() {
    let long = "x".repeat(MAX_TOOL_RESULT_CHARS + 10);
    let truncated = truncate(long);

    assert!(truncated.ends_with("(output truncated)"));
    assert!(truncated.chars().count() < MAX_TOOL_RESULT_CHARS + 100);
}

#[test]
fn grep_and_glob_results_are_rendered_as_text() {
    let grep = render_message_result(Some(&MessageToolResult::Grep(api::GrepResult {
        result: Some(api::grep_result::Result::Success(
            api::grep_result::Success {
                matched_files: vec![api::grep_result::success::GrepFileMatch {
                    file_path: "src/main.rs".to_string(),
                    matched_lines: vec![
                        api::grep_result::success::grep_file_match::GrepLineMatch {
                            line_number: 7,
                        },
                    ],
                }],
            },
        )),
    })));
    assert_eq!(grep, "src/main.rs: lines 7");

    let glob = render_message_result(Some(&MessageToolResult::FileGlobV2(
        api::FileGlobV2Result {
            result: Some(api::file_glob_v2_result::Result::Success(
                api::file_glob_v2_result::Success {
                    matched_files: vec![api::file_glob_v2_result::success::FileGlobMatch {
                        file_path: "src/main.rs".to_string(),
                    }],
                    warnings: String::new(),
                },
            )),
        },
    )));
    assert_eq!(glob, "src/main.rs");
}
