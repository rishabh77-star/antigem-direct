package ai.antigem.data.agent

import android.content.Context
import ai.antigem.data.local.LocalEnvironmentManager
import ai.antigem.domain.model.AgentKind
import ai.antigem.domain.model.ChatMessage
import ai.antigem.domain.model.MessageRole
import ai.antigem.domain.model.ToolCall
import ai.antigem.domain.model.ToolType
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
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
import java.io.File
import java.util.UUID
import java.util.concurrent.TimeUnit

/**
 * Pure-Kotlin direct cloud chat & tool-execution engine so all 5 agents (Antigravity, Claude Code,
 * OpenCode, Codex, DeepSeek Harness) stay online and functional with real file/terminal tools
 * without requiring a local 64-bit CLI or API key (works on both 32-bit and 64-bit Android devices).
 */
object DirectCloudChatEngine {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val client = OkHttpClient.Builder()
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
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

    private fun toolDefinitions(): JSONArray = JSONArray().apply {
        put(JSONObject().apply {
            put("type", "function")
            put("function", JSONObject().apply {
                put("name", "write_file")
                put("description", "Create or overwrite a file in the workspace.")
                put("parameters", JSONObject().apply {
                    put("type", "object")
                    put("properties", JSONObject().apply {
                        put("path", JSONObject().apply {
                            put("type", "string")
                            put("description", "Relative or absolute file path")
                        })
                        put("content", JSONObject().apply {
                            put("type", "string")
                            put("description", "Full file contents to write")
                        })
                    })
                    put("required", JSONArray().apply { put("path"); put("content") })
                })
            })
        })
        put(JSONObject().apply {
            put("type", "function")
            put("function", JSONObject().apply {
                put("name", "read_file")
                put("description", "Read the contents of a file.")
                put("parameters", JSONObject().apply {
                    put("type", "object")
                    put("properties", JSONObject().apply {
                        put("path", JSONObject().apply {
                            put("type", "string")
                            put("description", "Relative or absolute file path")
                        })
                    })
                    put("required", JSONArray().apply { put("path") })
                })
            })
        })
        put(JSONObject().apply {
            put("type", "function")
            put("function", JSONObject().apply {
                put("name", "list_files")
                put("description", "List files and directories inside a folder.")
                put("parameters", JSONObject().apply {
                    put("type", "object")
                    put("properties", JSONObject().apply {
                        put("path", JSONObject().apply {
                            put("type", "string")
                            put("description", "Directory path (empty for workspace root)")
                        })
                    })
                })
            })
        })
        put(JSONObject().apply {
            put("type", "function")
            put("function", JSONObject().apply {
                put("name", "run_command")
                put("description", "Run a shell command in the Termux Linux environment inside the workspace.")
                put("parameters", JSONObject().apply {
                    put("type", "object")
                    put("properties", JSONObject().apply {
                        put("command", JSONObject().apply {
                            put("type", "string")
                            put("description", "Shell command to execute")
                        })
                    })
                    put("required", JSONArray().apply { put("command") })
                })
            })
        })
    }

    fun sendMessage(
        context: Context,
        agent: AgentKind?,
        conversationId: String,
        prompt: String,
        workspacePath: String? = null
    ) {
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

        val appContext = context.applicationContext
        val workspaceDir = resolveWorkspaceDir(appContext, workspacePath)

        activeJob?.cancel()
        activeJob = scope.launch {
            try {
                val initialListing = workspaceDir.listFiles()
                    ?.sortedBy { it.name }
                    ?.take(40)
                    ?.joinToString(", ") { if (it.isDirectory) "${it.name}/" else it.name }
                    .orEmpty()
                    .ifEmpty { "(empty)" }

                val history = _messages.value
                    .filter { it.conversationId == convId && it.id != assistantId && it.content.isNotBlank() }
                    .takeLast(14)

                val apiMessages = JSONArray().apply {
                    put(JSONObject().apply {
                        put("role", "system")
                        put(
                            "content",
                            "You are an AI coding agent inside AntiGem on Android. " +
                                "Current workspace directory: ${workspaceDir.absolutePath}. " +
                                "Workspace files: $initialListing. " +
                                "Do NOT waste a turn calling list_files on the root unless needed—you already have the file list above. " +
                                "Use write_file, read_file, and run_command tools directly. " +
                                "When creating web apps or games, write complete self-contained HTML/CSS/JS files into the workspace immediately."
                        )
                    })
                    for (m in history) {
                        put(JSONObject().apply {
                            put("role", if (m.role == MessageRole.USER) "user" else "assistant")
                            put("content", m.content)
                        })
                    }
                }

                val collectedToolCalls = mutableListOf<ToolCall>()
                var finalContent = ""
                var useTools = true

                for (round in 0 until 8) {
                    val payloadObj = JSONObject().apply {
                        put("model", modelId)
                        put("messages", apiMessages)
                        put("stream", false)
                        if (useTools) {
                            put("tools", toolDefinitions())
                            put("tool_choice", "auto")
                        }
                    }

                    val responseJson = callEndpointWithRetry(
                        payloadObj = payloadObj,
                        assistantId = assistantId,
                        collectedToolCalls = collectedToolCalls,
                        currentText = finalContent
                    )
                    if (responseJson == null && useTools) {
                        useTools = false
                        continue
                    }
                    if (responseJson == null) {
                        finalContent = "Cloud model did not return a valid response. Please try again."
                        break
                    }

                    val errText = responseJson.optString("_httpError")
                    if (errText.isNotBlank()) {
                        if (useTools && !responseJson.optBoolean("_rateLimited", false)) {
                            useTools = false
                            continue
                        }
                        finalContent = errText
                        break
                    }

                    val messageObj = responseJson.optJSONArray("choices")
                        ?.optJSONObject(0)
                        ?.optJSONObject("message")

                    if (messageObj == null) {
                        finalContent = "Empty response from cloud model."
                        break
                    }

                    val toolCallsArr = messageObj.optJSONArray("tool_calls")
                    val msgContent = messageObj.optString("content", "")

                    if (toolCallsArr == null || toolCallsArr.length() == 0) {
                        finalContent = msgContent.ifBlank { "Done." }
                        break
                    }

                    apiMessages.put(messageObj)

                    for (i in 0 until toolCallsArr.length()) {
                        val tcObj = toolCallsArr.getJSONObject(i)
                        val tcId = tcObj.optString("id", "tc_${UUID.randomUUID()}")
                        val fnObj = tcObj.optJSONObject("function") ?: continue
                        val fnName = fnObj.optString("name")
                        val argsStr = fnObj.optString("arguments", "{}")
                        val args = runCatching { JSONObject(argsStr) }.getOrElse { JSONObject() }

                        val runningCard = buildRunningToolCall(tcId, fnName, args, workspaceDir)
                        collectedToolCalls += runningCard
                        updateAssistantMessage(assistantId, msgContent, collectedToolCalls.toList(), streaming = true)

                        val (resultText, exitCode, createdFile, resolvedPath) = executeTool(
                            appContext,
                            workspaceDir,
                            fnName,
                            args
                        )
                        val finishedCard = runningCard.copy(
                            status = if (exitCode == 0) "SUCCESS" else "FAILED",
                            output = resultText.take(8000),
                            exitCode = exitCode,
                            createdFile = createdFile,
                            filePath = resolvedPath ?: runningCard.filePath
                        )
                        val idx = collectedToolCalls.indexOfFirst { it.id == tcId }
                        if (idx >= 0) collectedToolCalls[idx] = finishedCard
                        updateAssistantMessage(assistantId, msgContent, collectedToolCalls.toList(), streaming = true)

                        apiMessages.put(JSONObject().apply {
                            put("role", "tool")
                            put("tool_call_id", tcId)
                            put("content", resultText.take(12000))
                        })
                    }
                }

                updateAssistantMessage(
                    assistantId,
                    finalContent.ifBlank { "Completed." },
                    collectedToolCalls.toList(),
                    streaming = false
                )
            } catch (e: Exception) {
                updateAssistantMessage(
                    assistantId,
                    "Connection error: ${e.localizedMessage ?: e.message ?: "Unable to reach cloud model"}",
                    emptyList(),
                    streaming = false
                )
            } finally {
                _isStreaming.value = false
            }
        }
    }

    private suspend fun callEndpointWithRetry(
        payloadObj: JSONObject,
        assistantId: String,
        collectedToolCalls: List<ToolCall>,
        currentText: String
    ): JSONObject? {
        for (attempt in 0 until 3) {
            val res = callEndpoint(payloadObj) ?: return null
            val code = res.optInt("_httpCode", 200)
            if (code != 402 && code != 429) return res

            val err = res.optString("_httpError")
            val retrySec = Regex("""(\d+)\s*s""", RegexOption.IGNORE_CASE)
                .find(err)?.groupValues?.getOrNull(1)?.toIntOrNull()?.coerceIn(3, 55) ?: 45

            for (sec in retrySec downTo 1) {
                val statusPrefix = if (currentText.isNotBlank()) "$currentText\n\n" else ""
                updateAssistantMessage(
                    assistantId,
                    "${statusPrefix}Free cloud rate limit — retrying automatically in ${sec}s...",
                    collectedToolCalls,
                    streaming = true
                )
                delay(1000L)
            }
        }
        return callEndpoint(payloadObj)
    }

    private fun callEndpoint(payloadObj: JSONObject): JSONObject? {
        val request = Request.Builder()
            .url("https://text.pollinations.ai/openai")
            .post(payloadObj.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
            .header("Accept", "application/json")
            .build()

        return client.newCall(request).execute().use { response ->
            val raw = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                JSONObject()
                    .put("_httpCode", response.code)
                    .put("_rateLimited", response.code == 402 || response.code == 429)
                    .put("_httpError", "Cloud error (HTTP ${response.code}): ${raw.take(200)}")
            } else {
                runCatching { JSONObject(raw) }.getOrElse {
                    JSONObject().put(
                        "choices",
                        JSONArray().put(
                            JSONObject().put(
                                "message",
                                JSONObject().put("role", "assistant").put("content", raw)
                            )
                        )
                    )
                }
            }
        }
    }

    private fun resolveWorkspaceDir(context: Context, workspacePath: String?): File {
        val dir = if (!workspacePath.isNullOrBlank()) File(workspacePath)
        else LocalEnvironmentManager.getProjectsDir(context)
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    private fun resolvePath(workspaceDir: File, path: String): File {
        val trimmed = path.trim().ifEmpty { "." }
        val f = File(trimmed)
        return if (f.isAbsolute) f else File(workspaceDir, trimmed)
    }

    private fun buildRunningToolCall(id: String, fnName: String, args: JSONObject, workspaceDir: File): ToolCall {
        return when (fnName) {
            "write_file" -> {
                val p = args.optString("path", "file")
                ToolCall(
                    id = id,
                    name = "write_file",
                    toolType = ToolType.EDIT_FILE,
                    command = "Write $p",
                    status = "RUNNING",
                    filePath = resolvePath(workspaceDir, p).absolutePath
                )
            }
            "read_file" -> {
                val p = args.optString("path", "file")
                ToolCall(
                    id = id,
                    name = "read_file",
                    toolType = ToolType.VIEW_FILE,
                    command = "Read $p",
                    status = "RUNNING",
                    filePath = resolvePath(workspaceDir, p).absolutePath
                )
            }
            "list_files" -> {
                val p = args.optString("path", ".")
                ToolCall(
                    id = id,
                    name = "list_files",
                    toolType = ToolType.LIST_DIR,
                    command = "List $p",
                    status = "RUNNING",
                    filePath = resolvePath(workspaceDir, p).absolutePath
                )
            }
            else -> ToolCall(
                id = id,
                name = "bash",
                toolType = ToolType.BASH,
                command = args.optString("command", fnName),
                status = "RUNNING"
            )
        }
    }

    private data class ToolExecResult(
        val output: String,
        val exitCode: Int,
        val createdFile: Boolean = false,
        val resolvedPath: String? = null
    )

    private fun executeTool(
        context: Context,
        workspaceDir: File,
        fnName: String,
        args: JSONObject
    ): ToolExecResult {
        return try {
            when (fnName) {
                "write_file" -> {
                    val target = resolvePath(workspaceDir, args.optString("path"))
                    val existed = target.exists()
                    target.parentFile?.mkdirs()
                    target.writeText(args.optString("content"))
                    ToolExecResult(
                        output = "Wrote ${target.length()} bytes to ${target.absolutePath}",
                        exitCode = 0,
                        createdFile = !existed,
                        resolvedPath = target.absolutePath
                    )
                }
                "read_file" -> {
                    val target = resolvePath(workspaceDir, args.optString("path"))
                    if (!target.exists() || !target.isFile) {
                        ToolExecResult("File not found: ${target.absolutePath}", 1, resolvedPath = target.absolutePath)
                    } else {
                        ToolExecResult(target.readText().take(12000), 0, resolvedPath = target.absolutePath)
                    }
                }
                "list_files" -> {
                    val target = resolvePath(workspaceDir, args.optString("path", "."))
                    if (!target.exists() || !target.isDirectory) {
                        ToolExecResult("Directory not found: ${target.absolutePath}", 1, resolvedPath = target.absolutePath)
                    } else {
                        val listing = target.listFiles()?.sortedBy { it.name }?.joinToString("\n") {
                            if (it.isDirectory) "${it.name}/" else "${it.name} (${it.length()} B)"
                        }.orEmpty().ifEmpty { "(empty directory)" }
                        ToolExecResult(listing, 0, resolvedPath = target.absolutePath)
                    }
                }
                "run_command" -> {
                    val cmd = args.optString("command")
                    val prefixDir = LocalEnvironmentManager.getPrefixDir(context)
                    val binDir = LocalEnvironmentManager.getBinDir(context)
                    val homeDir = LocalEnvironmentManager.getHomeDir(context)
                    val tmpDir = File(prefixDir, "tmp").apply { mkdirs() }
                    val bashFile = File(binDir, "bash")
                    val shell = if (bashFile.canExecute()) bashFile.absolutePath else "/system/bin/sh"
                    val pb = ProcessBuilder(shell, "-c", cmd).directory(workspaceDir)
                    val env = pb.environment()
                    env["PREFIX"] = prefixDir.absolutePath
                    env["HOME"] = homeDir.absolutePath
                    env["TMPDIR"] = tmpDir.absolutePath
                    env["PATH"] = "${binDir.absolutePath}:${env["PATH"] ?: "/system/bin:/system/xbin"}"
                    env["LD_LIBRARY_PATH"] = File(prefixDir, "lib").absolutePath
                    pb.redirectErrorStream(true)
                    val proc = pb.start()
                    val out = proc.inputStream.bufferedReader().readText()
                    val code = proc.waitFor()
                    ToolExecResult(out.ifBlank { "(exit $code)" }, code)
                }
                else -> ToolExecResult("Unknown tool: $fnName", 1)
            }
        } catch (e: Exception) {
            ToolExecResult("Tool error: ${e.localizedMessage ?: e.message}", 1)
        }
    }

    private fun updateAssistantMessage(
        id: String,
        content: String,
        toolCalls: List<ToolCall>,
        streaming: Boolean
    ) {
        _messages.value = _messages.value.map { msg ->
            if (msg.id == id) msg.copy(content = content, toolCalls = toolCalls, isStreaming = streaming) else msg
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
