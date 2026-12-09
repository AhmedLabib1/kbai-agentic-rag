# Supervisor and workspace

Run from the integrated checkout containing Member 4's index:

```powershell
python -m pip install -r kbai/app/requirements.txt -r kbai/indexing/requirements.txt
python -m streamlit run kbai/app/gui.py --server.address 127.0.0.1
```

The default workspace opens `.local/index.sqlite3`. Uploads, deletion and rebuilds
change that database. Select Knowledge Base, Chat, Sources, Agent Activity,
Retrieval Settings or Evaluation in the sidebar. The conversation records actual
worker calls, timings, retrieval rounds and outcomes. Each browser session gets its
own temporary memory. Model-backed workers require the credentials specified by
their owners. A worker error is shown in Chat and Agent Activity.

For team integration call `create_application(index=..., memory=..., evaluator=...)`
in a factory and pass the factory to `render(factory)`. It accepts the contracts in
`kbai/services.py`. Pass a worker mapping to inject test agents. The application
always wires the retriever to the supplied index. Upload a JSON array of EvalCase
objects in Evaluation; the evaluator supplies one EvalRow per case and mode.
Without a connected evaluator the view shows its availability and disables Run.
