package ai.antigem.data.agent

import ai.antigem.domain.model.AgentKind
import ai.antigem.domain.model.ChatMessage
import ai.antigem.domain.model.MessageRole
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID
import java.util.concurrent.TimeUnit

/**
 * Pure-Kotlin direct cloud chat fallback so all 5 agents (Antigravity, Claude Code, OpenCode,
 * Codex, DeepSeek Harness) stay online and functional without requiring a local 64-bit CLI,
 * Linux environment, or API key (works on both 32-bit and 64-bit Android devices).
 */
object DirectCloudChatEngine {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val client = OkHttpClient.Builder()
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    private val _messages = MutableStateFlow<List<ChatMessage>>(emptyList())
    val messages: StateFlow<List<ChatMessage>> = _messages.asStateFlow()

    private val _isStreaming = MutableStateFlow(false)
    val isStreaming: StateFlow<Boolean> = _isStreaming.asStateFlow()

    @Volatile
    private var activeJob: Job? = null

    private fun modelFor(agent: AgentKind?): String = when (agent) {
        AgentKind.AGY -> "gemini"
        AgentKind.CLAUDE -> "claude"
        AgentKind.OPENCODE -> "qwen-coder"
        AgentKind.CODEX -> "openai"
        AgentKind.DSH -> "deepseek"
        else -> "openai"
    }

    fun sendMessage(agent: AgentKind?, conversationId: String, prompt: String) {
        val convId = conversationId.ifBlank { "direct_${agent?.name ?: "agy"}" }
        val userMsg = ChatMessage(
            id = "dc_user_${UUID.randomUUID()}",
            conversationId = convId,
            role = MessageRole.USER,
            content = prompt
        )
        val assistantId = "dc_asst_${UUID.randomUUID()}"
        val modelId = modelFor(agent)
        val thinkingMsg = ChatMessage(
            id = assistantId,
            conversationId = convId,
            role = MessageRole.ASSISTANT,
            content = "",
            isStreaming = true,
            modelId = modelId
        )

        _messages.value = _messages.value + userMsg + thinkingMsg
        _isStreaming.value = true

        activeJob?.cancel()
        activeJob = scope.launch {
            try {
                val history = _messages.value
                    .filter { it.conversationId == convId && it.id != assistantId && it.content.isNotBlank() }
                    .takeLast(16)
                val messagesArray = JSONArray().apply {
                    put(JSONObject().apply {
                        put("role", "system")
                        put("content", "You are a helpful AI coding assistant running inside AntiGem.")
                    })
                    for (m in history) {
                        put(JSONObject().apply {
                            put("role", if (m.role == MessageRole.USER) "user" else "assistant")
                            put("content", m.content)
                        })
                    }
                }

                val payload = JSONObject().apply {
                    put("model", modelId)
                    put("messages", messagesArray)
                    put("stream", false)
                }.toString()

                val request = Request.Builder()
                    .url("https://text.pollinations.ai/openai")
                    .post(payload.toRequestBody("application/json; charset=utf-8".toMediaType()))
                    .header("Accept", "application/json")
                    .build()

                val replyText = client.newCall(request).execute().use { response ->
                    val raw = response.body?.string().orEmpty()
                    if (!response.isSuccessful) {
                        "Cloud error (HTTP ${response.code}): ${raw.take(200)}"
                    } else {
                        parseReply(raw)
                    }
                }
                updateAssistantMessage(assistantId, replyText, streaming = false)
            } catch (e: Exception) {
                updateAssistantMessage(
                    assistantId,
                    "Connection error: ${e.localizedMessage ?: e.message ?: "Unable to reach cloud model"}",
                    streaming = false
                )
            } finally {
                _isStreaming.value = false
            }
        }
    }

    private fun parseReply(raw: String): String {
        return try {
            val json = JSONObject(raw)
            val choices = json.optJSONArray("choices")
            val content = choices?.optJSONObject(0)?.optJSONObject("message")?.optString("content")
            if (!content.isNullOrBlank()) content else raw
        } catch (_: Exception) {
            raw.ifBlank { "Empty response from cloud model." }
        }
    }

    private fun updateAssistantMessage(id: String, content: String, streaming: Boolean) {
        _messages.value = _messages.value.map { msg ->
            if (msg.id == id) msg.copy(content = content, isStreaming = streaming) else msg
        }
    }

    fun stopStreaming() {
        activeJob?.cancel()
        activeJob = null
        _isStreaming.value = false
        _messages.value = _messages.value.map { msg ->
            if (msg.isStreaming) msg.copy(isStreaming = false) else msg
        }
    }
}
