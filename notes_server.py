from mcp.server.mcpserver import MCPServer

mcp = MCPServer("notes-server")
NOTES: dict[str, str] = {}

@mcp.tool()
def add_note(title: str, text: str) -> str:
    """Save a note under a title. Overwrites an existing note."""
    NOTES[title] = text
    return f"Saved note '{title}'"

@mcp.resource("notes://{title}")
def read_note(title: str) -> str:
    """Return the text of a saved note."""
    return NOTES.get(title, "Note not found")

@mcp.prompt()
def summarize_notes() -> str:
    """Ask the model to summarise every saved note."""
    joined = "\n".join(NOTES.values())
    return "Summarise these notes in 5 bullets:\n" + joined

if __name__ == "__main__":
    mcp.run(transport="stdio")      # use HTTP transport for remote servers