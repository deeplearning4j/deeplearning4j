package org.nd4j.linalg.dataset.curation.format;

/**
 * Built-in chat templates for instruction formatting.
 * Each template defines role prefixes/suffixes for formatting conversations.
 */
public enum ChatTemplate {

    CHATML(
        "<|im_start|>system\n", "<|im_end|>\n",
        "<|im_start|>user\n", "<|im_end|>\n",
        "<|im_start|>assistant\n", "<|im_end|>\n"
    ),

    ALPACA(
        "### Instruction:\n", "\n\n",
        "### Input:\n", "\n\n",
        "### Response:\n", "\n\n"
    ),

    SHAREGPT(
        "<|system|>\n", "</s>\n",
        "<|user|>\n", "</s>\n",
        "<|assistant|>\n", "</s>\n"
    ),

    LLAMA3(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n", "<|eot_id|>",
        "<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>",
        "<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>"
    ),

    PHI(
        "<|system|>\n", "<|end|>\n",
        "<|user|>\n", "<|end|>\n",
        "<|assistant|>\n", "<|end|>\n"
    ),

    GEMMA(
        "<start_of_turn>user\n", "\n\n",
        "<start_of_turn>user\n", "<end_of_turn>\n",
        "<start_of_turn>model\n", "<end_of_turn>\n"
    ),

    MISTRAL(
        "[INST] ", "\n\n",
        "[INST] ", " [/INST]",
        "", "</s>"
    ),

    QWEN(
        "<|im_start|>system\n", "<|im_end|>\n",
        "<|im_start|>user\n", "<|im_end|>\n",
        "<|im_start|>assistant\n", "<|im_end|>\n"
    ),

    RAW("", "\n", "", "\n", "", "\n");

    private final String systemPrefix;
    private final String systemSuffix;
    private final String userPrefix;
    private final String userSuffix;
    private final String assistantPrefix;
    private final String assistantSuffix;

    ChatTemplate(String systemPrefix, String systemSuffix,
                 String userPrefix, String userSuffix,
                 String assistantPrefix, String assistantSuffix) {
        this.systemPrefix = systemPrefix;
        this.systemSuffix = systemSuffix;
        this.userPrefix = userPrefix;
        this.userSuffix = userSuffix;
        this.assistantPrefix = assistantPrefix;
        this.assistantSuffix = assistantSuffix;
    }

    public String getPrefix(String role) {
        if (role == null) {
            return userPrefix;
        }
        switch (role) {
            case "system":
            case "developer":
                return systemPrefix;
            case "user":
                return userPrefix;
            case "assistant":
            case "model":
                return assistantPrefix;
            case "tool":
                if (this == CHATML || this == QWEN) {
                    return "<|im_start|>tool\n";
                }
                if (this == LLAMA3) {
                    return "<|start_header_id|>ipython<|end_header_id|>\n\n";
                }
                if (this == MISTRAL) {
                    return "[TOOL_RESULTS] ";
                }
                return userPrefix;
            default:
                return userPrefix;
        }
    }

    public String getSuffix(String role) {
        if (role == null) {
            return userSuffix;
        }
        switch (role) {
            case "system":
            case "developer":
                return systemSuffix;
            case "user":
                return userSuffix;
            case "assistant":
            case "model":
                return assistantSuffix;
            case "tool":
                if (this == MISTRAL) {
                    return " [/TOOL_RESULTS]";
                }
                return userSuffix;
            default:
                return userSuffix;
        }
    }

    public String getSystemPrefix() { return systemPrefix; }
    public String getSystemSuffix() { return systemSuffix; }
    public String getUserPrefix() { return userPrefix; }
    public String getUserSuffix() { return userSuffix; }
    public String getAssistantPrefix() { return assistantPrefix; }
    public String getAssistantSuffix() { return assistantSuffix; }
}
