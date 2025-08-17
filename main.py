from typing import Dict
from pydantic import BaseModel
from openai_agents import Agent, Runner, tool, dynamic_instruction
from openai_agents import ModelSettings, RunContextWrapper, input_guardrail


# User Context
class UserContext(BaseModel):
    username: str
    is_member: bool

# Tool Inputs
class BookSearchInput(BaseModel):
    title: str

class AvailabilityInput(BaseModel):
    title: str

# Fake Database
library_db = {
    "Python 101": {"available": 3},
    "AI for Beginners": {"available": 0},
    "Data Science Handbook": {"available": 5},
}

# Tools
@tool(name="search_book", description="Find if a book exists in the library")
def search_book(ctx: RunContextWrapper[UserContext], params: BookSearchInput) -> Dict:
    book = params.title
    if book in library_db:
        return {"exists": True, "message": f"'{book}' is available in the library."}
    else:
        return {"exists": False, "message": f"'{book}' is not in the library."}


@tool(name="check_availability", description="Check available copies (members only)")
def check_availability(ctx: RunContextWrapper[UserContext], params: AvailabilityInput) -> Dict:
    if not ctx.user.is_member:
        return {"error": "Only library members can check book availability."}

    book = params.title
    if book in library_db:
        count = library_db[book]["available"]
        return {"title": book, "available": count}
    else:
        return {"error": f"'{book}' not found in the library database."}


@tool(name="library_timings", description="Get library timings")
def library_timings(ctx: RunContextWrapper[UserContext]) -> Dict:
    return {"timings": "Library is open from 9 AM to 5 PM, Monday to Saturday."}

# Guardrails
@input_guardrail
def block_bad_words(ctx: RunContextWrapper[UserContext], user_input: str) -> bool:
    bad_words = ["stupid", "idiot", "nonsense"]
    for word in bad_words:
        if word in user_input.lower():
            return False
    return True

# Dynamic Instructions
@dynamic_instruction
def add_role_instruction(ctx: RunContextWrapper[UserContext]) -> str:
    if ctx.user.is_member:
        return f"You are helping {ctx.user.username}, who is a library member."
    else:
        return f"You are helping {ctx.user.username}, who is a guest."


agent = Agent(
    name="LibraryAssistant",
    instructions="You are a helpful library assistant. Answer politely.",
    tools=[search_book, check_availability, library_timings],
    dynamic_instructions=[add_role_instruction],
    guardrails=[block_bad_words],
    model=ModelSettings(model="gpt-4.1-mini"),
)

# Runner Execution
if __name__ == "__main__":
    runner = Runner(agent)

    user1 = UserContext(username="Ali", is_member=True)
    user2 = UserContext(username="Sara", is_member=False)

    print("\n--- Conversation with Ali (Member) ---")
    for response in runner.run_sync("Do you have 'Python 101'? How many copies are left?", user1):
        print(response)

    print("\n--- Conversation with Sara (Guest) ---")
    for response in runner.run_sync("Can you tell me if 'AI for Beginners' is available?", user2):
        print(response)

    print("\n--- Guardrail Test ---")
    for response in runner.run_sync("This library is stupid!", user1):
        print(response)