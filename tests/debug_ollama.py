import base64
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

def test_ollama_vision():
    print("Testing Ollama Vision...")
    try:
        llm = ChatOllama(model="llama3.2-vision", temperature=0.3)
        print("Invoking model with text only first...")
        res = llm.invoke("Hello, who are you?")
        print(f"Text Response: {res.content}")
        
        print("Invoking model with dummy image...")
        # Small red dot base64
        dummy_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAFCAYAAACNbyblAAAAHElEQVQI12P4//8/w38GIAXDIBKE0DHxgljNBAAO9TXL0Y4OHwAAAABJRU5ErkJggg=="
        
        msg = HumanMessage(content=[
            {"type": "text", "text": "What is this image?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{dummy_b64}"}}
        ])
        
        res = llm.invoke([msg])
        print(f"Image Response: {res.content}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_ollama_vision()
