import os
import json
import requests
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

# State definition
class AgentState(TypedDict):
    messages: Annotated[list, "conversation history"]
    next: str
    tool_input: str
    reason: str
    memory: dict
    scratchpad: list
    final_answer: str

# Initialize LLM with OpenRouter FREE model
llm = ChatOpenAI(
    model="openai/gpt-oss-20b:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
    default_headers={
        "HTTP-Referer": "https://github.com/meal-planner-agent",
        "X-Title": "Meal Planner Agent"
    }
)

# Tool implementations
def search_recipes(query: str, number: int = 3) -> dict:
    """Search for recipes using Spoonacular API"""
    api_key = os.getenv("SPOONACULAR_API_KEY")
    url = "https://api.spoonacular.com/recipes/complexSearch"
    
    params = {
        "apiKey": api_key,
        "query": query,
        "number": number,
        "addRecipeInformation": True,
        "fillIngredients": True
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        recipes = []
        for recipe in data.get("results", []):
            recipes.append({
                "id": recipe.get("id"),
                "title": recipe.get("title"),
                "servings": recipe.get("servings"),
                "readyInMinutes": recipe.get("readyInMinutes"),
                "ingredients": [ing.get("original") for ing in recipe.get("extendedIngredients", [])]
            })
        
        return {"success": True, "recipes": recipes}
    except Exception as e:
        return {"success": False, "error": str(e)}

def calculate_nutrition(recipe_id: int) -> dict:
    """Get nutritional information for a recipe"""
    api_key = os.getenv("SPOONACULAR_API_KEY")
    url = f"https://api.spoonacular.com/recipes/{recipe_id}/nutritionWidget.json"
    
    params = {"apiKey": api_key}
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        return {
            "success": True,
            "calories": data.get("calories"),
            "protein": data.get("protein"),
            "carbs": data.get("carbs"),
            "fat": data.get("fat")
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

def remember_preference(user_input: str, memory: dict) -> dict:
    """Extract and store user preferences"""
    # Simple keyword extraction for demo
    preferences = {}
    
    if "vegetarian" in user_input.lower():
        preferences["diet"] = "vegetarian"
    if "vegan" in user_input.lower():
        preferences["diet"] = "vegan"
    if "gluten" in user_input.lower():
        preferences["restrictions"] = "gluten-free"
    if "servings" in user_input.lower() or "people" in user_input.lower():
        # Extract number
        words = user_input.split()
        for i, word in enumerate(words):
            if word.isdigit():
                preferences["servings"] = int(word)
    
    memory.update(preferences)
    return {"success": True, "stored": preferences, "total_memory": memory}

def generate_shopping_list(recipes: list) -> dict:
    """Consolidate ingredients from recipes into shopping list"""
    shopping_list = {}
    
    for recipe in recipes:
        for ingredient in recipe.get("ingredients", []):
            # Simple consolidation by ingredient name
            key = ingredient.lower().split()[0] if ingredient else "unknown"
            if key not in shopping_list:
                shopping_list[key] = []
            shopping_list[key].append(ingredient)
    
    # Deduplicate
    final_list = []
    for key, items in shopping_list.items():
        final_list.extend(list(set(items)))
    
    return {"success": True, "shopping_list": final_list, "item_count": len(final_list)}

# Node functions
def planner_node(state: AgentState) -> AgentState:
    """LLM-based planner that decides next tool"""
    last_message = state["messages"][-1] if state["messages"] else ""
    memory_context = json.dumps(state.get("memory", {}))
    scratchpad_context = "\n".join(state.get("scratchpad", []))
    
    prompt = f"""You are a meal planning assistant. Based on the user's request, decide which tool to use next.

Available tools:
- search: Search for recipes (use for finding meals, dishes, recipes)
- calc: Calculate nutrition for a recipe ID
- remember: Store user preferences (diet, restrictions, servings)
- shopping: Generate shopping list from selected recipes
- final: Compose final answer when done

User request: {last_message}
Memory: {memory_context}
Scratchpad: {scratchpad_context}

Return ONLY valid JSON with this exact format:
{{"next": "search|calc|remember|shopping|final", "tool_input": "input for the tool", "reason": "brief reason"}}

Rules:
- Start with 'remember' if user mentions preferences
- Use 'search' to find recipes
- Use 'calc' if user asks about nutrition (provide recipe ID)
- Use 'shopping' after recipes are selected
- Use 'final' when ready to answer
"""
    
    response = llm.invoke(prompt)
    content = response.content.strip()
    
    # Parse JSON response
    try:
        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()
        
        decision = json.loads(content)
        state["next"] = decision.get("next", "final")
        state["tool_input"] = decision.get("tool_input", "")
        state["reason"] = decision.get("reason", "")
    except json.JSONDecodeError:
        # Fallback
        state["next"] = "final"
        state["tool_input"] = ""
        state["reason"] = "JSON parse error"
    
    return state

def search_node(state: AgentState) -> AgentState:
    """Execute recipe search"""
    query = state["tool_input"]
    result = search_recipes(query)
    
    note = f"SEARCH({query}): Found {len(result.get('recipes', []))} recipes"
    state["scratchpad"].append(note)
    
    # Store recipes in memory
    if result["success"]:
        state["memory"]["last_recipes"] = result["recipes"]
    
    return state

def calc_node(state: AgentState) -> AgentState:
    """Execute nutrition calculation"""
    recipe_id = state["tool_input"]
    
    try:
        recipe_id = int(recipe_id)
        result = calculate_nutrition(recipe_id)
        
        note = f"CALC({recipe_id}): {result.get('calories', 'N/A')} calories, {result.get('protein', 'N/A')} protein"
        state["scratchpad"].append(note)
    except ValueError:
        state["scratchpad"].append(f"CALC_ERROR: Invalid recipe ID {recipe_id}")
    
    return state

def remember_node(state: AgentState) -> AgentState:
    """Store user preferences"""
    user_input = state["messages"][-1] if state["messages"] else ""
    memory = state.get("memory", {})
    
    result = remember_preference(user_input, memory)
    state["memory"] = result["total_memory"]
    
    note = f"REMEMBER: Stored {result.get('stored', {})}"
    state["scratchpad"].append(note)
    
    return state

def shopping_node(state: AgentState) -> AgentState:
    """Generate shopping list"""
    recipes = state["memory"].get("last_recipes", [])
    
    if not recipes:
        state["scratchpad"].append("SHOPPING: No recipes to generate list from")
        return state
    
    result = generate_shopping_list(recipes)
    state["memory"]["shopping_list"] = result.get("shopping_list", [])
    
    note = f"SHOPPING: Generated list with {result.get('item_count', 0)} items"
    state["scratchpad"].append(note)
    
    return state

def final_node(state: AgentState) -> AgentState:
    """Compose final answer using memory and scratchpad"""
    memory = state.get("memory", {})
    scratchpad = state.get("scratchpad", [])
    
    recipes = memory.get("last_recipes", [])
    shopping_list = memory.get("shopping_list", [])
    preferences = {k: v for k, v in memory.items() if k not in ["last_recipes", "shopping_list"]}
    
    answer_parts = []
    
    if preferences:
        answer_parts.append(f"**Your Preferences:** {json.dumps(preferences, indent=2)}")
    
    if recipes:
        answer_parts.append(f"\n**Selected Recipes ({len(recipes)}):**")
        for i, recipe in enumerate(recipes[:3], 1):
            answer_parts.append(f"{i}. {recipe['title']} ({recipe.get('readyInMinutes', 'N/A')} min, {recipe.get('servings', 'N/A')} servings)")
    
    if shopping_list:
        answer_parts.append(f"\n**Shopping List ({len(shopping_list)} items):**")
        for item in shopping_list[:10]:
            answer_parts.append(f"- {item}")
        if len(shopping_list) > 10:
            answer_parts.append(f"... and {len(shopping_list) - 10} more items")
    
    if scratchpad:
        answer_parts.append(f"\n**Process Log:**")
        answer_parts.append("\n".join(scratchpad))
    
    state["final_answer"] = "\n".join(answer_parts) if answer_parts else "No results to display."
    state["next"] = "final"
    
    return state

# Build the graph
def build_graph():
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("search", search_node)
    workflow.add_node("calc", calc_node)
    workflow.add_node("remember", remember_node)
    workflow.add_node("shopping", shopping_node)
    workflow.add_node("final", final_node)
    
    # Set entry point
    workflow.set_entry_point("planner")
    
    # Add conditional edges from planner
    workflow.add_conditional_edges(
        "planner",
        lambda x: x["next"],
        {
            "search": "search",
            "calc": "calc",
            "remember": "remember",
            "shopping": "shopping",
            "final": "final"
        }
    )
    
    # Tool nodes loop back to planner
    workflow.add_edge("search", "planner")
    workflow.add_edge("calc", "planner")
    workflow.add_edge("remember", "planner")
    workflow.add_edge("shopping", "planner")
    
    # Final node ends
    workflow.add_edge("final", END)
    
    # Compile with memory
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app

# Demo function
def run_demo():
    """Run interactive demo"""
    app = build_graph()
    
    test_inputs = [
        "I'm vegetarian and cooking for 4 people",
        "Find me healthy pasta recipes",
        "What's the nutrition for the first recipe?",
        "Generate a shopping list for these recipes",
        "Show me everything",
        "Find quick breakfast ideas",
        "I need low-carb dinner options",
        "Calculate nutrition for recipe 716429",
        "Create shopping list",
        "What are my preferences?"
    ]
    
    print("=" * 80)
    print("MEAL PLANNER + GROCERIES LANGGRAPH AGENT DEMO")
    print("=" * 80)
    
    config = {"configurable": {"thread_id": "demo_session"}}
    
    for i, user_input in enumerate(test_inputs, 1):
        print(f"\n\n{'='*80}")
        print(f"TEST INPUT #{i}: {user_input}")
        print(f"{'='*80}\n")
        
        initial_state = {
            "messages": [user_input],
            "next": "",
            "tool_input": "",
            "reason": "",
            "memory": {},
            "scratchpad": [],
            "final_answer": ""
        }
        
        try:
            result = app.invoke(initial_state, config=config)
            
            print("FINAL ANSWER:")
            print(result.get("final_answer", "No answer generated"))
            
            print("\n--- State Snapshot ---")
            print(f"Memory: {json.dumps(result.get('memory', {}), indent=2)}")
            print(f"Steps taken: {len(result.get('scratchpad', []))}")
            
        except Exception as e:
            print(f"ERROR: {str(e)}")
        
        if i < len(test_inputs):
            input("\nPress Enter for next test...")
    
    print("\n\n" + "="*80)
    print("DEMO COMPLETED")
    print("="*80)

if __name__ == "__main__":
    run_demo()