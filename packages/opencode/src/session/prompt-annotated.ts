/**
 * ============================================================================
 * OpenCode Agent 核心循环 - 带详细中文注释版本
 * ============================================================================
 *
 * 这个文件是 prompt.ts 中 loop 函数的注释版本，帮助理解 Agent 的核心执行流程。
 * 原始文件位置: packages/opencode/src/session/prompt.ts (第 231-564 行)
 *
 * 核心架构概述:
 * - Agent 通过一个 while(true) 循环不断处理消息
 * - 每次循环检查是否有待处理的任务（子任务、压缩任务）
 * - 如果没有特殊任务，则进行正常的 LLM 调用和工具执行
 * - 循环持续直到 LLM 返回最终响应（不再需要工具调用）
 */

export const loop = fn(Identifier.schema("session"), async (sessionID) => {
  // ========================================================================
  // 第一阶段：初始化和并发控制
  // ========================================================================

  /**
   * start() 函数尝试获取该会话的执行锁
   * - 如果会话当前没有在运行，创建一个新的 AbortController 并返回其 signal
   * - 如果会话已经在运行（被其他调用占用），返回 undefined
   *
   * 这实现了单会话单执行的并发控制：同一时间只能有一个 loop 在处理同一个会话
   */
  const abort = start(sessionID)

  if (!abort) {
    /**
     * 如果 abort 为 undefined，说明会话已经在运行
     * 此时不启动新的循环，而是返回一个 Promise
     * 这个 Promise 会在原有循环完成时被 resolve
     *
     * 这样多个并发调用会"排队"等待，而不是启动多个循环
     */
    return new Promise<MessageV2.WithParts>((resolve, reject) => {
      const callbacks = state()[sessionID].callbacks
      callbacks.push({ resolve, reject })
    })
  }

  /**
   * defer() 是一个清理机制
   * 使用 `using` 关键字（TC39 Explicit Resource Management 提案）
   * 当函数退出（正常返回或异常）时，自动调用 cancel(sessionID)
   *
   * cancel() 会：
   * 1. 中止 AbortController
   * 2. 通知所有等待的回调
   * 3. 清理状态
   * 4. 设置会话状态为 idle
   */
  using _ = defer(() => cancel(sessionID))

  // ========================================================================
  // 第二阶段：主循环
  // ========================================================================

  /**
   * step 计数器记录循环执行的次数
   * 用于：
   * 1. 在第一步时触发标题生成和会话摘要
   * 2. 检查是否超过最大步数限制 (agent.maxSteps)
   */
  let step = 0

  while (true) {
    // ------------------------------------------------------------------------
    // 2.1 设置会话状态和日志
    // ------------------------------------------------------------------------

    /**
     * 将会话状态设置为 "busy"
     * 这会通知 UI 显示加载状态
     */
    SessionStatus.set(sessionID, { type: "busy" })
    log.info("loop", { step, sessionID })

    /**
     * 检查是否收到中止信号
     * 用户可以通过 UI 取消操作，这会触发 abort.aborted = true
     */
    if (abort.aborted) break

    // ------------------------------------------------------------------------
    // 2.2 获取和分析消息历史
    // ------------------------------------------------------------------------

    /**
     * 获取会话中的所有消息，并过滤掉已压缩的消息
     *
     * MessageV2.stream(sessionID) - 获取会话的消息流
     * MessageV2.filterCompacted() - 过滤掉被压缩替换的旧消息
     *
     * 返回的 msgs 是 MessageV2.WithParts[] 数组
     * 每个消息包含 info（消息元信息）和 parts（消息内容部分）
     */
    let msgs = await MessageV2.filterCompacted(MessageV2.stream(sessionID))

    /**
     * 从后向前扫描消息历史，找出关键消息：
     *
     * lastUser: 最后一条用户消息
     *   - 包含当前使用的 agent 和 model 配置
     *   - 是本次循环要响应的消息
     *
     * lastAssistant: 最后一条助手消息
     *   - 用于判断是否需要继续循环
     *
     * lastFinished: 最后一条已完成的助手消息
     *   - finish 字段不为空表示该消息已完成
     *   - 用于判断是否需要上下文压缩
     *
     * tasks: 待处理的任务列表
     *   - CompactionPart: 压缩任务
     *   - SubtaskPart: 子任务（调用子 Agent）
     */
    let lastUser: MessageV2.User | undefined
    let lastAssistant: MessageV2.Assistant | undefined
    let lastFinished: MessageV2.Assistant | undefined
    let tasks: (MessageV2.CompactionPart | MessageV2.SubtaskPart)[] = []

    for (let i = msgs.length - 1; i >= 0; i--) {
      const msg = msgs[i]

      // 找到最后的用户消息
      if (!lastUser && msg.info.role === "user")
        lastUser = msg.info as MessageV2.User

      // 找到最后的助手消息
      if (!lastAssistant && msg.info.role === "assistant")
        lastAssistant = msg.info as MessageV2.Assistant

      // 找到最后一条已完成的助手消息（有 finish 字段）
      if (!lastFinished && msg.info.role === "assistant" && msg.info.finish)
        lastFinished = msg.info as MessageV2.Assistant

      // 如果都找到了，可以提前退出
      if (lastUser && lastFinished) break

      // 收集未完成消息中的待处理任务
      const task = msg.parts.filter((part) =>
        part.type === "compaction" || part.type === "subtask"
      )
      if (task && !lastFinished) {
        tasks.push(...task)
      }
    }

    // ------------------------------------------------------------------------
    // 2.3 循环退出条件检查
    // ------------------------------------------------------------------------

    /**
     * 安全检查：必须有用户消息才能继续
     * 这应该永远不会发生，但作为防御性编程
     */
    if (!lastUser)
      throw new Error("No user message found in stream. This should never happen.")

    /**
     * 检查是否应该退出循环
     *
     * 条件组合：
     * 1. lastAssistant?.finish - 最后的助手消息已完成
     * 2. !["tool-calls", "unknown"].includes(lastAssistant.finish)
     *    - 完成原因不是"需要调用工具"或"未知"
     *    - 常见的完成原因："stop"（正常结束）、"length"（达到长度限制）
     * 3. lastUser.id < lastAssistant.id
     *    - 用户消息在助手消息之前（助手已经回复了）
     *
     * 满足所有条件时，表示助手已完成响应，可以退出循环
     */
    if (
      lastAssistant?.finish &&
      !["tool-calls", "unknown"].includes(lastAssistant.finish) &&
      lastUser.id < lastAssistant.id
    ) {
      log.info("exiting loop", { sessionID })
      break
    }

    // ------------------------------------------------------------------------
    // 2.4 步骤计数和首次处理
    // ------------------------------------------------------------------------

    step++

    /**
     * 第一步时的特殊处理：
     * - 异步生成会话标题（不阻塞主流程）
     * - 使用小型快速模型生成简短标题
     */
    if (step === 1)
      ensureTitle({
        session: await Session.get(sessionID),
        modelID: lastUser.model.modelID,
        providerID: lastUser.model.providerID,
        message: msgs.find((m) => m.info.role === "user")!,
        history: msgs,
      })

    /**
     * 获取当前使用的 AI 模型配置
     * 模型信息存储在用户消息中，包括 providerID 和 modelID
     */
    const model = await Provider.getModel(lastUser.model.providerID, lastUser.model.modelID)

    /**
     * 从任务队列中取出一个待处理任务
     * 使用 pop() 实现 LIFO（后进先出）的处理顺序
     */
    const task = tasks.pop()

    // ========================================================================
    // 第三阶段：子任务处理（SubTask）
    // ========================================================================

    /**
     * 子任务机制详解：
     *
     * 当主 Agent 需要执行复杂操作时，可以创建 SubtaskPart
     * SubtaskPart 会调用另一个 Agent（子 Agent）来处理
     *
     * 常见场景：
     * - build Agent 调用 explore Agent 来搜索代码
     * - 主 Agent 调用 general Agent 执行多步骤任务
     *
     * 子任务通过 TaskTool 执行，TaskTool 会：
     * 1. 创建一个新的子会话
     * 2. 使用指定的子 Agent 处理 prompt
     * 3. 返回执行结果
     */
    if (task?.type === "subtask") {
      // 初始化 TaskTool
      const taskTool = await TaskTool.init()

      /**
       * 创建助手消息来记录子任务执行
       * 这条消息会显示在对话历史中
       */
      const assistantMessage = (await Session.updateMessage({
        id: Identifier.ascending("message"),  // 生成递增的消息 ID
        role: "assistant",
        parentID: lastUser.id,                // 关联到用户消息
        sessionID,
        mode: task.agent,                     // 使用的 Agent 模式
        agent: task.agent,                    // 使用的 Agent 名称
        path: {
          cwd: Instance.directory,            // 当前工作目录
          root: Instance.worktree,            // 项目根目录
        },
        cost: 0,                              // 初始成本为 0
        tokens: {                             // 初始 token 统计
          input: 0,
          output: 0,
          reasoning: 0,
          cache: { read: 0, write: 0 },
        },
        modelID: model.id,
        providerID: model.providerID,
        time: {
          created: Date.now(),
        },
      })) as MessageV2.Assistant

      /**
       * 创建工具调用 Part 来记录 TaskTool 的执行
       * 状态设置为 "running" 表示正在执行
       */
      let part = (await Session.updatePart({
        id: Identifier.ascending("part"),
        messageID: assistantMessage.id,
        sessionID: assistantMessage.sessionID,
        type: "tool",
        callID: ulid(),                       // 唯一的调用 ID
        tool: TaskTool.id,                    // 工具名称
        state: {
          status: "running",
          input: {
            prompt: task.prompt,              // 子任务的 prompt
            description: task.description,    // 子任务描述
            subagent_type: task.agent,        // 子 Agent 类型
            command: task.command,            // 关联的命令（如果有）
          },
          time: {
            start: Date.now(),
          },
        },
      })) as MessageV2.ToolPart

      /**
       * 准备 TaskTool 的执行参数
       */
      const taskArgs = {
        prompt: task.prompt,
        description: task.description,
        subagent_type: task.agent,
        command: task.command,
      }

      /**
       * 触发工具执行前的插件钩子
       * 允许插件在工具执行前进行拦截或修改
       */
      await Plugin.trigger(
        "tool.execute.before",
        {
          tool: "task",
          sessionID,
          callID: part.id,
        },
        { args: taskArgs },
      )

      /**
       * 执行子任务
       *
       * taskTool.execute() 会：
       * 1. 创建子会话
       * 2. 使用指定的子 Agent 处理 prompt
       * 3. 等待子 Agent 完成
       * 4. 返回结果
       *
       * metadata 回调用于更新执行过程中的状态
       */
      let executionError: Error | undefined
      const result = await taskTool
        .execute(taskArgs, {
          agent: task.agent,
          messageID: assistantMessage.id,
          sessionID: sessionID,
          abort,                              // 传递中止信号
          async metadata(input) {
            // 更新工具状态（如进度信息）
            await Session.updatePart({
              ...part,
              type: "tool",
              state: {
                ...part.state,
                ...input,
              },
            } satisfies MessageV2.ToolPart)
          },
        })
        .catch((error) => {
          // 捕获执行错误，但不中断流程
          executionError = error
          log.error("subtask execution failed", {
            error,
            agent: task.agent,
            description: task.description
          })
          return undefined
        })

      /**
       * 触发工具执行后的插件钩子
       */
      await Plugin.trigger(
        "tool.execute.after",
        {
          tool: "task",
          sessionID,
          callID: part.id,
        },
        result,
      )

      /**
       * 更新助手消息的完成状态
       */
      assistantMessage.finish = "tool-calls"  // 表示执行了工具调用
      assistantMessage.time.completed = Date.now()
      await Session.updateMessage(assistantMessage)

      /**
       * 根据执行结果更新工具 Part 的状态
       */
      if (result && part.state.status === "running") {
        // 执行成功
        await Session.updatePart({
          ...part,
          state: {
            status: "completed",
            input: part.state.input,
            title: result.title,
            metadata: result.metadata,
            output: result.output,
            attachments: result.attachments,
            time: {
              ...part.state.time,
              end: Date.now(),
            },
          },
        } satisfies MessageV2.ToolPart)
      }

      if (!result) {
        // 执行失败
        await Session.updatePart({
          ...part,
          state: {
            status: "error",
            error: executionError
              ? `Tool execution failed: ${executionError.message}`
              : "Tool execution failed",
            time: {
              start: part.state.status === "running" ? part.state.time.start : Date.now(),
              end: Date.now(),
            },
            metadata: part.metadata,
            input: part.state.input,
          },
        } satisfies MessageV2.ToolPart)
      }

      /**
       * 添加合成用户消息
       *
       * 某些 AI 模型（如 Gemini）要求消息交替出现
       * 如果连续出现两条助手消息会报错
       *
       * 这里插入一条"合成"用户消息来保持消息交替
       * 提示 Agent 总结子任务输出并继续任务
       */
      const summaryUserMsg: MessageV2.User = {
        id: Identifier.ascending("message"),
        sessionID,
        role: "user",
        time: {
          created: Date.now(),
        },
        agent: lastUser.agent,
        model: lastUser.model,
      }
      await Session.updateMessage(summaryUserMsg)
      await Session.updatePart({
        id: Identifier.ascending("part"),
        messageID: summaryUserMsg.id,
        sessionID,
        type: "text",
        text: "Summarize the task tool output above and continue with your task.",
        synthetic: true,  // 标记为合成消息，不是真正的用户输入
      } satisfies MessageV2.TextPart)

      /**
       * 继续下一次循环
       * 主 Agent 会看到子任务的结果并继续处理
       */
      continue
    }

    // ========================================================================
    // 第四阶段：压缩任务处理（Compaction）
    // ========================================================================

    /**
     * 上下文压缩机制详解：
     *
     * 当对话历史变得很长时，会超出 AI 模型的上下文窗口限制
     * 压缩机制会：
     * 1. 使用 AI 模型总结早期对话内容
     * 2. 用摘要替换原始消息
     * 3. 保持最近的消息完整
     *
     * CompactionPart 标记需要进行压缩的位置
     */
    if (task?.type === "compaction") {
      const result = await SessionCompaction.process({
        messages: msgs,
        parentID: lastUser.id,
        abort,
        sessionID,
        auto: task.auto,  // 是否是自动触发的压缩
      })

      if (result === "stop") break  // 压缩过程中止
      continue                       // 压缩完成，继续下一次循环
    }

    // ========================================================================
    // 第五阶段：自动上下文溢出检测
    // ========================================================================

    /**
     * 自动检测上下文是否即将溢出
     *
     * 条件：
     * 1. lastFinished 存在 - 有已完成的助手消息
     * 2. lastFinished.summary !== true - 不是摘要消息
     * 3. SessionCompaction.isOverflow() - token 数量接近模型限制
     *
     * 如果检测到溢出，自动创建压缩任务
     */
    if (
      lastFinished &&
      lastFinished.summary !== true &&
      (await SessionCompaction.isOverflow({ tokens: lastFinished.tokens, model }))
    ) {
      await SessionCompaction.create({
        sessionID,
        agent: lastUser.agent,
        model: lastUser.model,
        auto: true,  // 标记为自动触发
      })
      continue  // 继续循环，下一次会处理压缩任务
    }

    // ========================================================================
    // 第六阶段：正常 LLM 处理流程
    // ========================================================================

    /**
     * 获取当前使用的 Agent 配置
     * Agent 配置包括：
     * - prompt: 系统提示词
     * - tools: 可用工具列表
     * - permission: 权限设置
     * - maxSteps: 最大执行步数
     */
    const agent = await Agent.get(lastUser.agent)

    /**
     * 检查是否达到最大步数限制
     * 如果是最后一步，会在消息中添加特殊提示
     * 让 Agent 知道必须在这一步完成任务
     */
    const maxSteps = agent.maxSteps ?? Infinity
    const isLastStep = step >= maxSteps

    /**
     * 插入提醒消息
     * 例如：
     * - plan Agent 会插入规划相关的提醒
     * - 从 plan 切换到 build 时会插入切换提醒
     */
    msgs = insertReminders({
      messages: msgs,
      agent,
    })

    /**
     * 创建 SessionProcessor 来处理 LLM 响应
     *
     * SessionProcessor 负责：
     * 1. 处理流式响应事件（text-delta, tool-call 等）
     * 2. 更新消息和 Part 状态
     * 3. 记录快照和生成补丁
     * 4. 检测 doom loop（工具重复调用）
     *
     * 同时创建一个新的助手消息来存储响应
     */
    const processor = SessionProcessor.create({
      assistantMessage: (await Session.updateMessage({
        id: Identifier.ascending("message"),
        parentID: lastUser.id,
        role: "assistant",
        mode: agent.name,
        agent: agent.name,
        path: {
          cwd: Instance.directory,
          root: Instance.worktree,
        },
        cost: 0,
        tokens: {
          input: 0,
          output: 0,
          reasoning: 0,
          cache: { read: 0, write: 0 },
        },
        modelID: model.id,
        providerID: model.providerID,
        time: {
          created: Date.now(),
        },
        sessionID,
      })) as MessageV2.Assistant,
      sessionID: sessionID,
      model,
      abort,
    })

    /**
     * 解析可用工具
     *
     * resolveTools() 会：
     * 1. 合并 Agent 默认工具和用户指定工具
     * 2. 根据权限过滤不可用的工具
     * 3. 将工具转换为 AI SDK 格式
     * 4. 添加 MCP 工具
     * 5. 包装执行函数以支持插件钩子
     */
    const tools = await resolveTools({
      agent,
      sessionID,
      model,
      tools: lastUser.tools,
      processor,
    })

    /**
     * 第一步时触发会话摘要生成
     * 用于在 UI 中显示会话预览
     */
    if (step === 1) {
      SessionSummary.summarize({
        sessionID: sessionID,
        messageID: lastUser.id,
      })
    }

    /**
     * 克隆消息以避免修改原始数据
     * 插件可能会修改消息内容
     */
    const sessionMessages = clone(msgs)

    /**
     * 触发消息转换插件钩子
     * 允许插件在发送给 LLM 之前修改消息
     */
    await Plugin.trigger("experimental.chat.messages.transform", {}, { messages: sessionMessages })

    /**
     * 核心：调用 LLM 处理消息
     *
     * processor.process() 会：
     * 1. 调用 LLM.stream() 发送请求
     * 2. 处理流式响应事件
     * 3. 执行工具调用
     * 4. 更新消息状态
     * 5. 记录成本和 token 使用
     *
     * 参数说明：
     * - user: 当前用户消息
     * - agent: Agent 配置
     * - abort: 中止信号
     * - sessionID: 会话 ID
     * - system: 系统提示词数组
     *   - SystemPrompt.environment(): 环境信息（工作目录、git 状态等）
     *   - SystemPrompt.custom(): 用户自定义指令
     * - messages: 消息历史
     *   - MessageV2.toModelMessage(): 转换为 AI SDK 格式
     *   - isLastStep 时添加 MAX_STEPS 提示
     * - tools: 可用工具
     * - model: AI 模型配置
     */
    const result = await processor.process({
      user: lastUser,
      agent,
      abort,
      sessionID,
      system: [
        ...(await SystemPrompt.environment()),  // 环境信息
        ...(await SystemPrompt.custom())        // 自定义指令
      ],
      messages: [
        ...MessageV2.toModelMessage(sessionMessages),
        // 如果是最后一步，添加特殊提示
        ...(isLastStep
          ? [
              {
                role: "assistant" as const,
                content: MAX_STEPS,  // "这是最后一步，必须完成任务"
              },
            ]
          : []),
      ],
      tools,
      model,
    })

    /**
     * 检查处理结果
     * - "stop": 处理完成或被中止，退出循环
     * - 其他: 继续下一次循环（可能有更多工具要执行）
     */
    if (result === "stop") break
    continue
  }

  // ========================================================================
  // 第七阶段：清理和返回结果
  // ========================================================================

  /**
   * 清理过期的压缩数据
   * 删除不再需要的历史摘要
   */
  SessionCompaction.prune({ sessionID })

  /**
   * 从消息流中找到最后的助手消息并返回
   * 同时通知所有等待的回调（并发调用者）
   */
  for await (const item of MessageV2.stream(sessionID)) {
    if (item.info.role === "user") continue  // 跳过用户消息

    // 通知所有排队等待的调用者
    const queued = state()[sessionID]?.callbacks ?? []
    for (const q of queued) {
      q.resolve(item)
    }

    return item  // 返回最后的助手消息
  }

  // 这应该永远不会执行到
  throw new Error("Impossible")
})


/**
 * ============================================================================
 * resolveTools - 工具解析函数
 * ============================================================================
 *
 * 这个函数负责：
 * 1. 合并 Agent 默认工具配置和用户指定的工具配置
 * 2. 从工具注册表获取所有可用工具
 * 3. 根据 Agent 权限过滤工具
 * 4. 将工具转换为 AI SDK 格式
 * 5. 添加 MCP（Model Context Protocol）工具
 * 6. 为每个工具包装执行函数，添加插件钩子支持
 */
async function resolveTools(input: {
  agent: Agent.Info
  model: Provider.Model
  sessionID: string
  tools?: Record<string, boolean>
  processor: SessionProcessor.Info
}) {
  using _ = log.time("resolveTools")  // 性能日志

  const tools: Record<string, AITool> = {}

  /**
   * 合并工具配置
   * 优先级：用户指定 > Agent 权限配置 > Agent 默认配置
   *
   * 工具配置是 Record<string, boolean>
   * - true: 启用该工具
   * - false: 禁用该工具
   */
  const enabledTools = pipe(
    input.agent.tools,                         // Agent 默认工具配置
    mergeDeep(await ToolRegistry.enabled(input.agent)),  // 根据权限过滤
    mergeDeep(input.tools ?? {}),              // 用户指定的覆盖
  )

  /**
   * 遍历注册表中的所有工具
   * ToolRegistry.tools() 返回当前 Agent 可用的工具列表
   */
  for (const item of await ToolRegistry.tools(input.model.providerID, input.agent)) {
    // 检查工具是否被启用（支持通配符匹配）
    if (Wildcard.all(item.id, enabledTools) === false) continue

    // 转换 Zod schema 为 JSON Schema（某些 Provider 需要特殊处理）
    const schema = ProviderTransform.schema(input.model, z.toJSONSchema(item.parameters))

    /**
     * 使用 AI SDK 的 tool() 函数创建工具定义
     */
    tools[item.id] = tool({
      id: item.id as any,
      description: item.description,           // 工具描述（给 AI 看的）
      inputSchema: jsonSchema(schema as any),  // 参数 Schema

      /**
       * 工具执行函数
       * 当 AI 决定调用这个工具时，这个函数会被执行
       */
      async execute(args, options) {
        // 触发执行前的插件钩子
        await Plugin.trigger(
          "tool.execute.before",
          {
            tool: item.id,
            sessionID: input.sessionID,
            callID: options.toolCallId,
          },
          { args },
        )

        // 执行实际的工具逻辑
        const result = await item.execute(args, {
          sessionID: input.sessionID,
          abort: options.abortSignal!,
          messageID: input.processor.message.id,
          callID: options.toolCallId,
          extra: { model: input.model },
          agent: input.agent.name,

          /**
           * metadata 回调用于更新工具执行过程中的状态
           * 例如：显示执行进度、中间结果等
           */
          metadata: async (val) => {
            const match = input.processor.partFromToolCall(options.toolCallId)
            if (match && match.state.status === "running") {
              await Session.updatePart({
                ...match,
                state: {
                  title: val.title,
                  metadata: val.metadata,
                  status: "running",
                  input: args,
                  time: { start: Date.now() },
                },
              })
            }
          },
        })

        // 触发执行后的插件钩子
        await Plugin.trigger(
          "tool.execute.after",
          {
            tool: item.id,
            sessionID: input.sessionID,
            callID: options.toolCallId,
          },
          result,
        )

        return result
      },

      /**
       * 将工具结果转换为模型输出格式
       */
      toModelOutput(result) {
        return {
          type: "text",
          value: result.output,
        }
      },
    })
  }

  /**
   * 添加 MCP 工具
   * MCP (Model Context Protocol) 是一个扩展协议
   * 允许通过外部服务器提供额外的工具
   */
  for (const [key, item] of Object.entries(await MCP.tools())) {
    if (Wildcard.all(key, enabledTools) === false) continue

    const execute = item.execute
    if (!execute) continue

    // 包装 MCP 工具的执行函数，添加插件钩子支持
    item.execute = async (args, opts) => {
      await Plugin.trigger(
        "tool.execute.before",
        { tool: key, sessionID: input.sessionID, callID: opts.toolCallId },
        { args },
      )

      const result = await execute(args, opts)

      await Plugin.trigger(
        "tool.execute.after",
        { tool: key, sessionID: input.sessionID, callID: opts.toolCallId },
        result,
      )

      // 处理 MCP 工具返回的内容
      const textParts: string[] = []
      const attachments: MessageV2.FilePart[] = []

      for (const contentItem of result.content) {
        if (contentItem.type === "text") {
          textParts.push(contentItem.text)
        } else if (contentItem.type === "image") {
          attachments.push({
            id: Identifier.ascending("part"),
            sessionID: input.sessionID,
            messageID: input.processor.message.id,
            type: "file",
            mime: contentItem.mimeType,
            url: `data:${contentItem.mimeType};base64,${contentItem.data}`,
          })
        }
      }

      return {
        title: "",
        metadata: result.metadata ?? {},
        output: textParts.join("\n\n"),
        attachments,
        content: result.content,
      }
    }

    item.toModelOutput = (result) => ({
      type: "text",
      value: result.output,
    })

    tools[key] = item
  }

  return tools
}
