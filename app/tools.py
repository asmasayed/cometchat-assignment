import os
from langchain.tools import tool
import json

ORDER_FILE_PATH=os.path.join(os.path.dirname(__file__),"../data/orders.json")

@tool("order_lookup")  # Custom name
def lookup_order(order_id: str) -> str:
    """
    Look up the status and details of a customer's order.
    Use this tool whenever a customer asks about their order status or delivery.
    """
    clean_order_id=order_id.strip().upper()

    try:
        with open(ORDER_FILE_PATH,"r",encoding="utf-8") as f:
            data=json.load(f)
            orders=data.get("orders",[])
    except FileNotFoundError:
        return "System Error: Order database is offline"

    # Find the requested order
    found_order=next((o for o in orders if o["order_id"]==clean_order_id),None)
    if not found_order:
        return f"Order {clean_order_id} not found. Please ask the user to verify their ID."

    #Whitelist strictly safe fields to prevent data leaks
    safe_order_data={
        "order_id":found_order.get("order_id"),
        "status":found_order.get("status"),
        "items":found_order.get("items",[]),
        "placed_at":found_order.get("placed_at"),
        "customer_safe_message": found_order.get("customer_safe_message")
    }

    # Suppress delivery details for cancelled/returned orders
    curr_status=found_order.get("status")
    if curr_status not in ["cancelled","returned"]:
        safe_order_data["shipped_at"] = found_order.get("shipped_at")
        safe_order_data["estimated_delivery"] = found_order.get("estimated_delivery")
        safe_order_data["carrier"] = found_order.get("carrier")
        safe_order_data["tracking_number"] = found_order.get("tracking_number")

    return json.dumps(safe_order_data,indent=2)

if __name__ == "__main__":
    # Test normalization
    print(lookup_order.invoke("ORD-1004"))

# if __name__ == "__main__":
#     # Let's test the specific exception order you found!
#     print("Testing Exception Order:")
#     print(lookup_order.invoke("ORD-1010")