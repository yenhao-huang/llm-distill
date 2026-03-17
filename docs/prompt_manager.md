# Prompt Manager

`PromptManager` 會讀取 `configs/prompt/*.yml`，把每筆 `TeacherInput` 組成 teacher model 要吃的 messages。

## Prompt config 格式

prompt config 必須同時包含 `system` 和 `user`：

```yaml
system: |
  You are a helpful teacher model for LLM distillation.
  Provide accurate and concise answers.

user: |
  {question}
```

- `system`: system message，定義 teacher 的角色、回答風格、限制。
- `user`: user message template，會用 `TeacherInput` 的欄位做 placeholder 替換。

## `{question}` 是什麼

`{question}` 是 template placeholder。

在執行時，`PromptManager` 會把它替換成該筆 `TeacherInput.question` 的內容。

例如這筆 input：

```json
{
  "id": "mmlu_1",
  "question": "Question:\n2+2=?",
  "image": null,
  "metadata": {}
}
```

配上這個 template：

```yaml
user: |
  {question}
```

最後送給 model 的 user content 會是：

```text
Question:
2+2=?
```

## system / user 怎麼組成

最後 messages 會長這樣：

```json
[
  { "role": "system", "content": "..." },
  { "role": "user", "content": "..." }
]
```

- `system` 來自 prompt config 的 `system`
- `user` 來自 prompt config 的 `user`，並套用 placeholder 替換

## 可用的 placeholder

`PromptManager` 目前可從這些欄位取值：

- `{id}` -> `TeacherInput.id`
- `{question}` -> `TeacherInput.question`
- `{image}` -> `TeacherInput.image`
- `{metadata}` -> `TeacherInput.metadata`
- `{xxx}` -> 若 `metadata` 內有 key `xxx`，也可以直接使用

例如：

```json
{
  "id": "sample_1",
  "question": "What is 2+2?",
  "image": null,
  "metadata": {
    "subject": "math"
  }
}
```

可搭配：

```yaml
user: |
  Subject: {subject}
  Question: {question}
```

## `metadata.system_prompt` 覆蓋規則

若某筆 `TeacherInput.metadata` 內有 `system_prompt`，它會優先於 prompt config 的 `system`。

也就是說：

- 有 `metadata.system_prompt` -> 用 sample 自己的 system prompt
- 沒有 `metadata.system_prompt` -> 用 `configs/prompt/*.yml` 的 `system`

這讓不同資料集可以共用同一個 prompt config，但針對特定 sample 或資料集覆蓋 system prompt。

## image 的處理

若 `TeacherInput.image` 有值，`user` message 不會只是純字串，而是變成 multimodal content：

```json
[
  { "type": "text", "text": "<formatted user prompt>" },
  { "type": "image_url", "image_url": { "url": "<image>" } }
]
```

若 `image` 是 `null`，則 `user` content 就是單純文字。
