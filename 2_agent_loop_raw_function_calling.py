from dotenv import load_dotenv
load_dotenv()

import ollama
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


@traceable(run_agent="tool")
def get_product_price(product : str)-> float:
    """ Look up the price of the product in the catalog"""
    print(f" >> Executing get_product_price(product='{product}')")
    prices = {"laptop":82000.00,"keyboard":1000.00,"headphones": 2000.00}
    return prices.get(product,0)

@traceable(run_agent="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply  a discount tier to a price and return the final price 
    Availabe tiers: bronze,silver,gold."""
    print(f" >>Executing apply_discount(price={price},discount_tier='{discount_tier}')")
    discount_percentages = {"bronze":5, "silver": 12,"gold": 23}
    discount = discount_percentages.get(discount_tier,0)
    return round(price*(1-discount/100),2)


tools_for_llm = [
      {
        "type": "function",
        "function" : {
            "name" : "get_product_price",
            "description" : "Look up the price of a product in the catalog",
            "parameters"  : {
                "type" : "object",
                "properties": {
                  "product" : {
                     "type" : "string",
                     "description" : "The product name, e.g: 'laptop','headphones','keyboard'",
                    },
                },
                "required": ["product"],
            },
        },   
    },
        {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]

@traceable(name="Ollama Chat",run_agent="llm")
def ollama_chat_traceable(messages):
    return ollama.chat(model=MODEL,tools=tools_for_llm,messages=messages)


@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    tools_dict = {
        "get_product_price" : get_product_price,
        "apply_discount" : apply_discount
    }

    print(f"Question:{question}")

    messages = [
        {
         "role": "system",
            "content": (
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            ),
        },    
        {"role":"user","content": question},
    ]

    for iteration in range(1,MAX_ITERATIONS+1):
        
        print(f"-----ITERATION {iteration} -----")

        response = ollama_chat_traceable(messages=messages)
        ai_message = response.message
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content


        print("NUMBER OF TOOL CALLS:", len(tool_calls))

        for call in tool_calls:
            print("TOOL NAME:", call.function.name)
            print("TOOL ARGUMENTS:", call.function.arguments)
        tool_name = call.function.name
        tool_args = call.function.arguments

        print(f" [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use(**tool_args)
        
        print(f" [Tool Result]: {observation}")

        messages.append(ai_message)
        messages.append(
           { 
            "role" : "tool",
            "content" : str(observation),
           }
        )


    print("ERROR: Max iterations reached")
    return None



if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount")
