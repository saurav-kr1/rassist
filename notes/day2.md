1 Python doesn't enforce type hints. So why does pydantic care about them?
ans: python does not ensure but we want to ensure that data coming from api is present in proper format as we required 

2 What happens when a Paper gets "year": "2023" (a string)? Try it and explain.
ans: string is converted into int 

3 Why do we clean DOIs as soon as data arrives, instead of later?
ans: the same paper comes from Zotero, Scopus and OpenAlex with DOIs written differently (https://doi.org/..., doi:..., upper case). Cleaning once at the door means every later step can compare DOIs directly to find duplicates, and nobody downstream has to remember to clean them.

4 What does SecretStr protect you from?
ans: accidentally leaking an API key. When printed or logged it shows ********** instead of the real value; you must call get_secret_value() on purpose to read it.

5 When would you use logger.warning instead of print?
ans: print is for output the user asked for (search results). logger.warning is for something unexpected that the program survived, like skipping a bad record. Logs have a level, time and module name, and can be turned up or down with LOG_LEVEL without changing code.
