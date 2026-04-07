def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, respecting word boundaries.

    Args:
        text: Input text to split.
        chunk_size: Target maximum character length of each chunk.
        overlap: Number of characters of overlap between consecutive chunks.

    Returns:
        List of text chunks.  Returns empty list for blank input.
    """
    if not text or not text.strip():
        return []

    words = text.split()
    chunks: list[str] = []
    start = 0

    while start < len(words):
        # Greedily accumulate words until chunk_size is exceeded.
        end = start
        char_count = 0
        while end < len(words):
            addition = len(words[end]) + (1 if char_count else 0)  # +1 for space
            if char_count + addition > chunk_size and end > start:
                break
            char_count += addition
            end += 1

        chunks.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        # Walk backward from the last word to find the overlap boundary.
        back = end - 1
        back_chars = 0
        while back > start:
            cost = len(words[back]) + 1
            if back_chars + cost > overlap:
                break
            back_chars += cost
            back -= 1

        next_start = back + 1
        # Guarantee forward progress even when overlap >= chunk_size.
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks
