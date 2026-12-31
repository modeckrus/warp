use ai::api_keys::CustomEndpointSchema;
use serde_json::json;

use super::*;

#[test]
fn endpoint_url_does_not_duplicate_the_schema_path() {
    assert_eq!(
        endpoint_url("http://127.0.0.1:8080/v1", "/chat/completions"),
        "http://127.0.0.1:8080/v1/chat/completions"
    );
    assert_eq!(
        endpoint_url(
            "http://127.0.0.1:8080/v1/chat/completions",
            "/chat/completions"
        ),
        "http://127.0.0.1:8080/v1/chat/completions"
    );
}

#[test]
fn parses_plain_command() {
    assert_eq!(
        parse_command("git status", None),
        Some("git status".to_string())
    );
}

#[test]
fn parses_command_from_code_fence() {
    assert_eq!(
        parse_command("```bash\nls -la\n```", None),
        Some("ls -la".to_string())
    );
    assert_eq!(
        parse_command("```ls -la```", None),
        Some("ls -la".to_string())
    );
}

#[test]
fn strips_prompt_characters_and_blank_lines() {
    assert_eq!(
        parse_command("\n\n$ cargo test\n", None),
        Some("cargo test".to_string())
    );
    assert_eq!(
        parse_command("> npm install", None),
        Some("npm install".to_string())
    );
}

#[test]
fn rejects_unusable_replies() {
    assert_eq!(parse_command("", None), None);
    assert_eq!(parse_command("   \n  ", None), None);
    assert_eq!(parse_command("{\"command\": \"ls\"}", None), None);
}

#[test]
fn rejects_command_that_does_not_start_with_prefix() {
    assert_eq!(parse_command("git status", Some("cargo ")), None);
    assert_eq!(
        parse_command("cargo test", Some("cargo ")),
        Some("cargo test".to_string())
    );
}

#[test]
fn extracts_chat_completions_text() {
    let json = json!({
        "choices": [{ "message": { "role": "assistant", "content": "ls -la" } }]
    });
    assert_eq!(
        extract_text(CustomEndpointSchema::OpenaiChatCompletions, &json),
        Some("ls -la".to_string())
    );
}

#[test]
fn extracts_responses_text() {
    let with_output_text = json!({ "output_text": "ls -la" });
    assert_eq!(
        extract_text(CustomEndpointSchema::OpenaiResponses, &with_output_text),
        Some("ls -la".to_string())
    );

    let with_output = json!({
        "output": [{
            "type": "message",
            "content": [{ "type": "output_text", "text": "ls -la" }]
        }]
    });
    assert_eq!(
        extract_text(CustomEndpointSchema::OpenaiResponses, &with_output),
        Some("ls -la".to_string())
    );
}

#[test]
fn extracts_anthropic_text() {
    let json = json!({ "content": [{ "type": "text", "text": "ls -la" }] });
    assert_eq!(
        extract_text(CustomEndpointSchema::AnthropicMessages, &json),
        Some("ls -la".to_string())
    );
}

#[test]
fn missing_text_is_none() {
    assert_eq!(
        extract_text(CustomEndpointSchema::OpenaiChatCompletions, &json!({})),
        None
    );
}

#[test]
fn prompt_includes_context_and_prefix() {
    let request = GenerateAIInputSuggestionsRequest {
        context_messages: vec!["{\"input\":\"ls\"}".to_string()],
        history_context: "cargo build -> cargo test".to_string(),
        system_context: Some("{\"shell\":\"bash\"}".to_string()),
        rejected_suggestions: vec!["ls".to_string()],
        prefix: Some("cargo ".to_string()),
        block_context: None,
        previous_result: None,
    };

    let (system, user) = build_prompt(&request);

    assert!(system.contains("single most likely next command"));
    assert!(user.contains("{\"input\":\"ls\"}"));
    assert!(user.contains("cargo build -> cargo test"));
    assert!(user.contains("{\"shell\":\"bash\"}"));
    assert!(user.contains("already typed the prefix"));
    assert!(user.contains("cargo "));
}

#[test]
fn prompt_without_prefix_says_input_is_empty() {
    let request = GenerateAIInputSuggestionsRequest::default();
    let (_, user) = build_prompt(&request);
    assert!(user.contains("terminal input is currently empty"));
}
fn test_target(base_url: &str, schema: CustomEndpointSchema) -> CustomNextCommandTarget {
    CustomNextCommandTarget {
        base_url: base_url.to_string(),
        api_key: "test-key".to_string(),
        model: "test-model".to_string(),
        schema,
    }
}

fn test_client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

#[tokio::test]
async fn calls_openai_chat_completions_endpoint() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/chat/completions")
        .match_header("authorization", "Bearer test-key")
        .match_body(mockito::Matcher::PartialJson(json!({
            "model": "test-model",
            "stream": false,
        })))
        .with_body(json!({ "choices": [{ "message": { "content": "cargo test" } }] }).to_string())
        .create_async()
        .await;

    let request = GenerateAIInputSuggestionsRequest::default();
    let response = generate_with_client(
        &test_client(),
        &test_target(
            &format!("{}/v1/", server.url()),
            CustomEndpointSchema::OpenaiChatCompletions,
        ),
        &request,
    )
    .await
    .unwrap();

    assert_eq!(response.most_likely_action, "cargo test");
    assert_eq!(response.commands, vec!["cargo test".to_string()]);
    mock.assert_async().await;
}

#[tokio::test]
async fn calls_anthropic_messages_endpoint() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/messages")
        .match_header("x-api-key", "test-key")
        .match_header("anthropic-version", "2023-06-01")
        .with_body(json!({ "content": [{ "type": "text", "text": "ls -la" }] }).to_string())
        .create_async()
        .await;

    let request = GenerateAIInputSuggestionsRequest::default();
    let response = generate_with_client(
        &test_client(),
        &test_target(&server.url(), CustomEndpointSchema::AnthropicMessages),
        &request,
    )
    .await
    .unwrap();

    assert_eq!(response.most_likely_action, "ls -la");
    mock.assert_async().await;
}

#[tokio::test]
async fn surfaces_error_status_from_endpoint() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/chat/completions")
        .with_status(500)
        .with_body("boom")
        .create_async()
        .await;

    let request = GenerateAIInputSuggestionsRequest::default();
    let error = generate_with_client(
        &test_client(),
        &test_target(&server.url(), CustomEndpointSchema::OpenaiChatCompletions),
        &request,
    )
    .await
    .unwrap_err();

    assert!(matches!(
        error,
        AIApiError::ErrorStatus(status, body) if status.as_u16() == 500 && body == "boom"
    ));
}

#[tokio::test]
async fn returns_empty_response_when_command_ignores_prefix() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/chat/completions")
        .with_body(json!({ "choices": [{ "message": { "content": "cargo test" } }] }).to_string())
        .create_async()
        .await;

    let request = GenerateAIInputSuggestionsRequest {
        prefix: Some("git ".to_string()),
        ..Default::default()
    };
    let response = generate_with_client(
        &test_client(),
        &test_target(&server.url(), CustomEndpointSchema::OpenaiChatCompletions),
        &request,
    )
    .await
    .unwrap();

    assert!(response.most_likely_action.is_empty());
    assert!(response.commands.is_empty());
}
#[test]
fn only_terllm_models_take_the_completion_path() {
    assert!(is_terllm_model("terllm"));
    assert!(is_terllm_model("Terllm-v5"));
    assert!(!is_terllm_model("dory"));
    assert!(!is_terllm_model("gpt-4o"));
}

#[test]
fn terllm_prompt_uses_the_training_format() {
    let request = GenerateAIInputSuggestionsRequest {
        context_messages: vec![
            json!({
                "input": "ls",
                "output": "ignored",
                "context": { "pwd": "/nonexistent-terllm-test", "git_branch": "main", "exit_code": 0 },
            })
            .to_string(),
            json!({
                "input": "git status",
                "context": { "pwd": "/nonexistent-terllm-test", "git_branch": "main", "exit_code": 1 },
            })
            .to_string(),
        ],
        history_context: [
            json!({ "command": "git status" }).to_string(),
            json!({ "command": "git commit -m x" }).to_string(),
            json!({ "command": "git status" }).to_string(),
            json!({ "command": "ls" }).to_string(),
        ]
        .join("\n"),
        prefix: Some("git ".to_string()),
        ..Default::default()
    };

    assert_eq!(
        build_terllm_prompt(&request, "git "),
        "<|cwd|>/nonexistent-terllm-test<|ls|><|git|>main -> - | <|env|>\n\
         <|hist|>$ ls\n$ git status  # exit 1\
         <|cand|>git status\ngit commit -m x<|cmd|>git "
    );
}

#[test]
fn terllm_history_candidates_are_newest_first_and_capped() {
    let history = vec![
        "git status".to_string(),
        "git commit".to_string(),
        "git status".to_string(),
        "git push".to_string(),
        "git pull".to_string(),
        "ls".to_string(),
    ];

    assert_eq!(
        terllm_history_cands(&history, "git "),
        vec!["git pull", "git push", "git status"]
    );
    assert!(terllm_history_cands(&history, "").is_empty());
    assert!(terllm_history_cands(&["git ".to_string()], "git ").is_empty());
    let too_long = "x".repeat(TERLLM_CAND_CHARS + 1);
    assert!(terllm_history_cands(&[too_long], "x").is_empty());
}

#[test]
fn terllm_listing_sorts_like_the_training_data() {
    assert_eq!(
        terllm_name_less(".bashrc", "README"),
        std::cmp::Ordering::Less
    );
    assert_eq!(terllm_name_less("A", "b"), std::cmp::Ordering::Less);
    assert_eq!(terllm_name_less(".git", ".git"), std::cmp::Ordering::Equal);
    assert!(terllm_listing("/nonexistent-terllm-test").is_empty());
}

#[test]
fn terllm_continuation_keeps_confident_tokens_only() {
    let confident = json!({
        "completion_probabilities": [
            { "token": " te", "logprob": -0.1 },
            { "token": "st", "logprob": -0.2 },
            { "token": " --flag", "logprob": -1.6 },
            { "token": "ignored", "logprob": 0.0 },
        ],
    });
    assert_eq!(
        terllm_continuation(&confident, TERLLM_CONFIDENCE, false),
        " test"
    );

    let doubtful_word = json!({
        "completion_probabilities": [
            { "token": " car", "logprob": -0.1 },
            { "token": "go", "logprob": -1.6 },
        ],
    });
    assert_eq!(
        terllm_continuation(&doubtful_word, TERLLM_CONFIDENCE, false),
        " "
    );

    let stopped_at_end = json!({
        "completion_probabilities": [
            { "token": " ls", "logprob": -0.1 },
            { "token": "<|end|>", "logprob": 0.0 },
        ],
    });
    assert_eq!(
        terllm_continuation(&stopped_at_end, TERLLM_CONFIDENCE, false),
        " ls"
    );

    let prob_field = json!({
        "completion_probabilities": [{ "token": " ls", "prob": 0.95 }],
    });
    assert_eq!(
        terllm_continuation(&prob_field, TERLLM_CONFIDENCE, false),
        " ls"
    );

    assert_eq!(
        terllm_continuation(&json!({}), TERLLM_CONFIDENCE, false),
        ""
    );
}

#[test]
fn terllm_empty_input_takes_the_first_token_and_a_lower_threshold() {
    assert_eq!(terllm_confidence(""), TERLLM_CONFIDENCE_EMPTY_INPUT);
    assert_eq!(terllm_confidence("git "), TERLLM_CONFIDENCE);

    let unsure_first_token = json!({
        "completion_probabilities": [
            { "token": "echo", "logprob": -0.6 },
            { "token": " hi", "logprob": -0.1 },
        ],
    });
    assert_eq!(
        terllm_continuation(&unsure_first_token, TERLLM_CONFIDENCE, false),
        ""
    );
    assert_eq!(
        terllm_continuation(&unsure_first_token, TERLLM_CONFIDENCE_EMPTY_INPUT, false),
        "echo hi"
    );

    let undecided_first_token = json!({
        "completion_probabilities": [
            { "token": "git", "logprob": -1.6 },
            { "token": " status", "logprob": -0.7 },
            { "token": " --short", "logprob": -2.5 },
        ],
    });
    assert_eq!(
        terllm_continuation(&undecided_first_token, TERLLM_CONFIDENCE_EMPTY_INPUT, true),
        "git status"
    );
    assert_eq!(
        terllm_continuation(&undecided_first_token, TERLLM_CONFIDENCE_EMPTY_INPUT, false),
        ""
    );
}

#[test]
fn terllm_command_appends_the_continuation_to_what_was_typed() {
    assert_eq!(
        terllm_command("git ", "status"),
        Some("git status".to_string())
    );
    assert_eq!(terllm_command("", " ls -la"), Some(" ls -la".to_string()));
    assert_eq!(terllm_command("git ", "   "), None);
    assert_eq!(terllm_command("git ", ""), None);
    assert_eq!(terllm_command("git ", "status\nrm -rf /"), None);
}

#[tokio::test]
async fn terllm_model_calls_the_completion_endpoint() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/completion")
        .match_body(mockito::Matcher::PartialJson(json!({
            "n_predict": TERLLM_N_PREDICT,
            "temperature": 0,
            "stop": ["<|end|>", "\n"],
            "cache_prompt": true,
            "n_probs": 1,
        })))
        .with_body(
            json!({
                "content": "status",
                "completion_probabilities": [
                    { "token": "st", "logprob": -0.05 },
                    { "token": "atus", "logprob": -0.05 },
                ],
            })
            .to_string(),
        )
        .create_async()
        .await;

    let request = GenerateAIInputSuggestionsRequest {
        prefix: Some("git ".to_string()),
        ..Default::default()
    };
    let target = CustomNextCommandTarget {
        model: "terllm".to_string(),
        ..test_target(&server.url(), CustomEndpointSchema::OpenaiChatCompletions)
    };
    let response = generate_with_client(&test_client(), &target, &request)
        .await
        .unwrap();

    assert_eq!(response.most_likely_action, "git status");
    assert_eq!(response.commands, vec!["git status".to_string()]);
    mock.assert_async().await;
}
