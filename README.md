# mcp-danbooru-characters

An MCP server that lets AI models look up Danbooru anime character visual tags for image generation. Compatible with any booru-aware image generator.

## What it does

Given a character name or a set of visual traits, the server returns structured danbooru tag strings ready to paste into an image prompt. It understands relationships between character variants, can split appearance from outfit tags, and guides the model when a tag is ambiguous.

## Dataset

Character data comes from the [booru-characters](https://huggingface.co/datasets/Sn0w123/booru-characters) dataset by **Sn0w123** on Hugging Face. It contains 21,000+ structured Danbooru character entries with gender, characteristics, clothing, copyright, and relationship graph fields.

## Tag vocabulary search (`suggest_tags`)

`suggest_tags` maps a natural-language concept ("camera angled low looking up", "soft god rays through the trees") to the canonical Danbooru tags the image model was trained on. It runs a lexical-dominant hybrid: literal tag-name containment plus a semantic search over each tag's Danbooru wiki description. The embeddings are precomputed into `data/tag_vocab/` (regenerate with `scripts/build_tag_vocab.py`); at runtime only the query is embedded.

**Credits / attribution**

- Tag descriptions: [**patvessel/danbooru-rag-G-v3**](https://huggingface.co/datasets/patvessel/danbooru-rag-G-v3) (licensed **CC-BY-SA-4.0**), a cleaned form of the Danbooru tag wiki ([patvessel/danbooru-wiki-2606](https://huggingface.co/datasets/patvessel/danbooru-wiki-2606)). Wiki content © its Danbooru contributors.
- Embedding model: [**sentence-transformers/all-MiniLM-L6-v2**](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Runtime embeddings via [**fastembed**](https://github.com/qdrant/fastembed) (ONNX, no PyTorch).

## Tag index (`check_tags`, `search_tags`)

`data/vocabulary/danbooru/` holds the Danbooru tag index (`tags.json`: general, character and series tags with at least 100 posts, and aliases), a taxonomy that files each tag under a kind (`taxonomy.json`), and the index description (`info.json`). They came from the easel plugin, which now leaves everything Danbooru to this server. `scripts/build_taxonomy.py` rebuilds `taxonomy.json` from the Danbooru wiki tag-group pages, one request per second (`--discover` prints the pages and subsections); read the diff before committing a rebuild.

## Character descriptions

Every character record is filtered when the data loads, so no tool returns anything else: `characteristics` and `clothing` keep only appearance (hair, eyes, ears, wings, tails, horns) and ordinary clothing. Tags the bundled taxonomy flags explicit, exposure tags, and any tag with a revealing or body-focused word (swimwear, lingerie, see-through, breasts and the like) are dropped, and a tag the taxonomy does not know is dropped unless it is a known everyday hairstyle or garment, or colours and shape words in front of one (`white dress`, `cat tail`). Many characters are minors or look like children; their descriptions must never sexualize them. `DANBOORU_CHARACTER_FILTER=off` serves the dataset lists unfiltered.

## Tools

| Tool | Description |
|---|---|
| `get_character_tags(tag)` | Exact lookup by Danbooru tag name. Returns `character_tag` and `prompt_tags`. |
| `search_characters(query, max_results)` | Fuzzy search by name or series. Ranked by relevance and popularity. |
| `find_characters_by_trait(traits, max_results)` | Search by visual traits (e.g. `"1girl, blue hair, twintails"`). Suggests similar tags when a trait is not found. |
| `get_character_appearance(name)` | Returns gender + characteristics only (no outfit). |
| `get_character_outfit(name)` | Returns clothing tags only. |
| `get_character_variants(name, max_results)` | Lists costume/form variants of a character. |
| `list_series_characters(series, max_results)` | Lists all characters from a franchise, sorted by popularity. |
| `check_tags(tags)` | Checks a list of tags against the Danbooru index (tags with at least 100 posts): `ok` with category, kind and post count, `alias` with the canonical tag, `not_found` with suggestions, or `not_checked` for quality/rating/artist tags. |
| `search_tags(query, kind, limit)` | Finds tags whose names hold the query words, most common first, optionally narrowed to a category or a kind (appearance, garment, pose, framing, lighting, background, ...). |
| `suggest_tags(concept, max_results)` | Turns a natural-language scene/pose/lighting/camera concept (e.g. `"camera angled low looking up"`) into native Danbooru tags. Semantic + lexical search over the tag vocabulary. |
| `get_related_tags(tags, ...)` | Returns Danbooru tags that co-occur with the input tag(s), from co-occurrence data. |

## Prompts

| Prompt | Description |
|---|---|
| `generate_image_prompt(character_name, extra_tags)` | Guided workflow to build a finished Anima prompt for a character. |
| `find_character_for_scene(scene_description, preferred_series, max_results)` | Guided workflow to find a character matching a scene description. |

## Installation

### Option A — run directly with `uvx` (recommended)

```bash
uvx --from git+https://github.com/tcpassos/mcp-danbooru-characters mcp-danbooru
```

### Option B — install from source

```bash
git clone https://github.com/tcpassos/mcp-danbooru-characters
cd mcp-danbooru-characters
pip install -e .
mcp-danbooru
```

## MCP client configuration

Add the server to your MCP client config (e.g. Claude Desktop `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "danbooru-characters": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/tcpassos/mcp-danbooru-characters",
        "mcp-danbooru"
      ]
    }
  }
}
```

Or if running from a local install:

```json
{
  "mcpServers": {
    "danbooru-characters": {
      "command": "mcp-danbooru"
    }
  }
}
```

### Over HTTP

stdio is the default. To serve the tools to a client in another process or machine (a
chat UI such as Open WebUI, for example), use streamable HTTP:

```bash
DANBOORU_TRANSPORT=http DANBOORU_HTTP_HOST=0.0.0.0 DANBOORU_HTTP_PORT=8766 \
DANBOORU_HTTP_TOKEN=<token> mcp-danbooru
```

The endpoint is `http://<host>:<port>/mcp`, and every request must carry
`Authorization: Bearer <token>`. A server bound to anything other than `127.0.0.1`,
`localhost` or `::1` refuses to start without a token, and a token shorter than 24
characters is refused. Generate one with
`python -c "import secrets; print(secrets.token_urlsafe(32))"`.

| Variable | Default | Meaning |
|---|---|---|
| `DANBOORU_TRANSPORT` | `stdio` | `stdio` or `http` |
| `DANBOORU_HTTP_HOST` | `127.0.0.1` | Bind address |
| `DANBOORU_HTTP_PORT` | `8766` | Port |
| `DANBOORU_HTTP_TOKEN` | — | Bearer token; required unless bound to loopback |

## Usage example

Ask your AI assistant:

> "Generate an Anima prompt for Hatsune Miku"

The model will call `generate_image_prompt("hatsune miku")`, follow the workflow steps, and return:

```
masterpiece, best quality, absurdres, hatsune miku, vocaloid, 1girl, long hair, twintails, aqua hair, aqua eyes, detached sleeves, thighhighs, skirt
```

> "Find me a character with purple hair and purple eyes from the Fate series"

The model will call `find_character_for_scene`, extract traits, call `find_characters_by_trait`, cross-reference with `list_series_characters("fate")`, and present the top matches.

## License

MIT
