# Neuradix AI Elliot

Neuradix AI Efficient LLM Elliot researches a language-model architecture with
bounded inference state and shared recurrent computation, implemented in Python
and Rust.

The initial implementation, mathematical contract, validation and research
roadmap are being prepared in a dedicated pull request. The project is experimental;
no GPT-class capability or efficiency result has been established.

## Project policy

Future implementation follows the [Elliot project policy](docs/project-policy.md):
a general-purpose low-RAM core for everyday use and software programming, with
optional application integrations including the Neuradix Robotics Platform.
The initial inference target is an ordinary 8–16 GB computer, with local SSD
allowed and minimal extra delay. These are research goals, not measured results.

Developers and coding agents must read [AGENTS.md](AGENTS.md) before making
implementation changes. [CLAUDE.md](CLAUDE.md) points to the same instructions.

