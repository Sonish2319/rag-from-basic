import re # re -> regression

def clean_text(text):

    if not isinstance(text, str):
        raise TypeError("Input text must be string")

      # Normalize Windows and old Mac line endings

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # replcae tabs with spaces

    text = text.replace("\t", " ")

    # Normalize repeated spaces within each line
    text = re.sub(r" {2,}", " ", text)

    # remove whitespace at the start and end
    text = text.strip()

    # Reduce 3 or more consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text

     