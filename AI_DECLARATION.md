# AI declaration

"AI" here refers to Claude Opus 5.5, used through Claude Code.

**Experimentation.** We designed the experimentation and documentation workflow, in which structured, focused runs lead to written findings and decisions, and we operated the experiment runs. We used AI to brainstorm experimental designs and to identify problems. We drove these discussions, analyzed and interpreted the results, and made the final design decisions.

**Coding.** We used Claude Code with detailed prompts and a project instruction file (`CLAUDE.md`). We planned changes with `/plan` and reviewed each plan. For code-heavy development, such as the hyperparameter search and the game interface, we used the `/superpowers` workflow and reviewed and edited its plans and specifications. We reviewed all outputs thoroughly, edited code directly where needed, and relied on rigorous test cases and a continuous-integration pipeline.

**Research.** We used AI for a targeted literature review and confirmed the citations manually. All non-original ideas are cited.

**Writing.** We outlined the key ideas and the structure of the report and wrote parts of the draft in plain language. We then used AI to polish it.
