from src.text_processor import clean_text

messy_text = """
    Python     is a programming language.



    It is used in AI and ML.

    Python\t supports automation.
"""

cleaned = clean_text(messy_text)

# repr() is a built-in Python function that returns the official string representation of an object.
# Its main purpose is to show an object in a way that makes its actual contents easier to inspect and debug.

print("Before cleaning:\n")
print(repr(messy_text))

print("\nAFTER CLEANING:")
print(repr(cleaned))