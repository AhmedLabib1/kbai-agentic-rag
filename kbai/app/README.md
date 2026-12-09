# Serchny workspace

Run from the integrated checkout:

```powershell
python -m pip install -r kbai/app/requirements.txt -r kbai/indexing/requirements.txt
python -m streamlit run kbai/app/gui.py --server.address 127.0.0.1
```

The default workspace opens `.local/index.sqlite3`. Uploads, deletion and rebuilds
change that database. Select Knowledge Base, Chat, Sources, Agent Activity,
Retrieval Settings or Evaluation in the sidebar. The conversation records actual
worker calls, timings, retrieval rounds and outcomes. Each browser session gets its
own Member 7 memory for the lifetime of the application session. The
model-backed agents use the shared client. Set `GEMINI_API_KEY` or
`OPENAI_API_KEY` in the shell before launching Streamlit. Set `KBAI_PROVIDER`
and `KBAI_MODEL` to choose a specific provider and model. The generator and
evaluation baselines use the same pinned model and temperature. Retrieval and
reranking use pretrained local models. A worker error appears in Chat and
Agent Activity.

Use **Evaluation → Run built-in benchmark** for the fictional university
dataset. It uses a temporary index and a separate chat session, so it leaves
your uploaded documents and chat history intact. To run the benchmark from
the command line and save JSON/CSV reports, use:

```powershell
python -m kbai.evaluation --factory kbai.app.runtime:create_benchmark_application
```

For team integration call `create_application(index=..., memory=..., evaluator=...)`
in a factory and pass the factory to `render(factory)`. It accepts the contracts in
`kbai/services.py`. Pass a worker mapping to inject test agents. The application
always wires the retriever to the supplied index. Upload a JSON array of EvalCase
objects in Evaluation; the evaluator supplies one EvalRow per case and mode.
Without a connected evaluator the view shows its availability and disables Run.
