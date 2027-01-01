package org.nd4j.linalg.dataset.curation.format;

import java.io.Serializable;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Represents a single turn in a conversation with a role, text content,
 * and optional tool-calling or multimodal attachment metadata.
 */
public class ConversationTurn implements Serializable {
    private static final long serialVersionUID = 1L;

    private final String role;
    private final String content;
    private final String toolCallId;
    private final List<String> imageRefs;
    private final List<String> audioRefs;

    public ConversationTurn(String role, String content) {
        this(role, content, null, Collections.emptyList(), Collections.emptyList());
    }

    public ConversationTurn(String role, String content, String toolCallId,
                            List<String> imageRefs, List<String> audioRefs) {
        this.role = Objects.requireNonNull(role, "role must not be null");
        this.content = Objects.requireNonNull(content, "content must not be null");
        this.toolCallId = toolCallId;
        this.imageRefs = imageRefs == null ? Collections.emptyList() : Collections.unmodifiableList(imageRefs);
        this.audioRefs = audioRefs == null ? Collections.emptyList() : Collections.unmodifiableList(audioRefs);
    }

    public static ConversationTurn system(String content) {
        return new ConversationTurn("system", content);
    }

    public static ConversationTurn developer(String content) {
        return new ConversationTurn("developer", content);
    }

    public static ConversationTurn user(String content) {
        return new ConversationTurn("user", content);
    }

    public static ConversationTurn assistant(String content) {
        return new ConversationTurn("assistant", content);
    }

    public static ConversationTurn tool(String content) {
        return new ConversationTurn("tool", content);
    }

    public static ConversationTurn tool(String content, String toolCallId) {
        return new ConversationTurn("tool", content, toolCallId, Collections.emptyList(), Collections.emptyList());
    }

    public String getRole() {
        return role;
    }

    public String getContent() {
        return content;
    }

    public String getToolCallId() {
        return toolCallId;
    }

    public List<String> getImageRefs() {
        return imageRefs;
    }

    public List<String> getAudioRefs() {
        return audioRefs;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof ConversationTurn)) return false;
        ConversationTurn that = (ConversationTurn) o;
        return role.equals(that.role) && content.equals(that.content);
    }

    @Override
    public int hashCode() {
        return Objects.hash(role, content);
    }

    @Override
    public String toString() {
        return "ConversationTurn{role='" + role + "', content='" + content + "'}";
    }
}
