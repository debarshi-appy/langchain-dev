from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import BaseMessage
from pyboxen import boxen


def boxen_print(*args, **kwargs):
    print(boxen(*args, **kwargs))


class ChatModelStartHandler(BaseCallbackHandler):
    def on_chat_model_start(self, serialized, messages, **kwargs):
        print("\n\n\n\n=============Sending Messages=============\n\n")
        for message in messages[0]:
            cls_name = message.__class__.__name__
            msg_type = getattr(message, "type", "unknown")
            content = getattr(message, "content", "")
            additional_kwargs = getattr(message, "additional_kwargs", {})

            print(f"{cls_name} ({msg_type})")

            if msg_type == "system":
                boxen_print(content, title="system", color="yellow")

            elif msg_type == "human":
                boxen_print(content, title="human", color="green")

            elif msg_type == "ai" or cls_name == "AIMessageChunk":
                if additional_kwargs and "function_call" in additional_kwargs:
                    call = additional_kwargs["function_call"]
                    boxen_print(
                        f"running tool {call.get('name')} with args {call.get('arguments')}",
                        title="function_call",
                        color="cyan"
                    )
                else:
                    boxen_print(content or "<chunk has no content>", title="ai_chunk", color="blue")

            elif msg_type == "function":
                boxen_print(content, title="function", color="purple")

            else:
                boxen_print(content, title=msg_type)
