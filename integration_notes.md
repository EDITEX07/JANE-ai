# Integration notes

1. Deploy the trained adapter behind a **private** OpenAI-compatible inference endpoint.
2. Keep `JANE_NEURAL_CORE_ENABLED=false` initially.
3. Add the endpoint settings as server-side secrets/environment variables only.
4. Connect the adapter to the primary text-chat path only, behind a feature flag.
5. Keep Gemini/media analysis, image/video handling, OCR, web search, memory extraction, Boardroom agents, and specialized tool calls on their existing paths during phase 1.
6. Run shadow comparisons and a held-out evaluation set before enabling user traffic.
7. Enable for internal testing only after review; keep a one-setting rollback to the existing provider.
8. Never expose endpoint API keys in the browser, repository, logs, or chat output.

The provided `app/app.py` is the latest supplied application file. This package does not silently patch it to use an untrained adapter. Integration must be performed only after training and endpoint evaluation.
