# Serchny workspace

Run from the integrated checkout containing Member 4's index:

```powershell
python -m pip install -r kbai/app/requirements.txt -r kbai/indexing/requirements.txt
python -m streamlit run kbai/app/gui.py --server.address 127.0.0.1
```

The default workspace opens `.local/index.sqlite3`. Uploads, deletion and rebuilds
change that database. Select Knowledge Base, Chat, Sources, Agent Activity,
Retrieval Settings or Evaluation in the sidebar. The conversation records actual
worker calls, timings, retrieval rounds and outcomes. Each browser session gets its
own temporary memory. The router, planner, query rewriter and evidence grader
use the shared model client. Configure a supported provider and key in the same
environment that launches Streamlit. The reranker loads its pretrained
cross-encoder locally. A worker error is shown in Chat and Agent Activity.

The current team branches supply retrieval through evidence grading.
The generator and verifier are still starter modules. The UI-to-index
integration test injects a generator, verifier and evaluator to exercise the
rest of the conversation and display paths.

For team integration call `create_application(index=..., memory=..., evaluator=...)`
in a factory and pass the factory to `render(factory)`. It accepts the contracts in
`kbai/services.py`. Pass a worker mapping to inject test agents. The application
always wires the retriever to the supplied index. Upload a JSON array of EvalCase
objects in Evaluation; the evaluator supplies one EvalRow per case and mode.
Without a connected evaluator the view shows its availability and disables Run.
