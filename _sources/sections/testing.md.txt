# Testing

What the RESource test suite guarantees, and how to run it.

```{admonition} Run the suite
:class: tip

    uv sync --locked --all-extras
    uv run pytest
```

The catalogue below is the suite's own guide, included from
[`tests/README.md`](https://github.com/DeltaE/RESource/blob/main/tests/README.md)
so that it has a single source.

---

```{include} ../../../tests/README.md
:heading-offset: 1
:relative-docs: ../
:end-before: <!-- website:private-start
```

```{include} ../../../tests/README.md
:heading-offset: 1
:relative-docs: ../
:start-after: <!-- website:private-end -->
```
