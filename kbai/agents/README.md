# Running an agent

Each module implements one BaseAgent and returns its named result type. During implementation, run the relevant unit test and call the class through execute(state) to validate its result. The supervisor owns writes to State. The role map is in docs/roles.json. The examples directory contains offline data for development.
