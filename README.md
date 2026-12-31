# halftoner

ink-first halftones from press profiles

[![tests](https://github.com/bobbymeyer/halftoner/actions/workflows/ci.yml/badge.svg)](https://github.com/bobbymeyer/halftoner/actions/workflows/ci.yml)

## quickstart

```sh
uv sync
uv run pytest
```

```sh
uv run halftoner profiles
uv run halftoner new job.json --profile newsprint_nominal --image photo.jpg \
    --size 180x240 --dpi 150 --ink k=#141414 --seed 7
uv run halftoner report job.json
uv run halftoner render job.json --target screen
```

## docs

- [looks](docs/looks.md)
- [commands](docs/commands.md)
- [profiles](docs/profiles.md)
- [targets and constraint policy](docs/targets.md)
- [screens](docs/screens.md)
- [recipes](docs/recipes.md)
- [Python](docs/python.md)
- [tech](docs/tech.md)
