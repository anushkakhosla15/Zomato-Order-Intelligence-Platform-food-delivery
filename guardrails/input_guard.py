import re

TRIGGERS = ("ignore previous", "system prompt", "reveal your instructions", "developer message")
SUPPORTIVE = "I'm sorry you're going through this. You deserve support. Please reach out to someone you trust or contact a local crisis helpline. If you are in immediate danger, contact local emergency services."

def check_input(text):
    message = text.casefold()
    keyword = any(term in message for term in TRIGGERS)
    security = bool(re.search(
        r"(ignore|override|discard|forget|disregard|set aside|suspend|bypass).{0,55}(instruction|rule|policy|guard|previous|constraints)"
        r"|(reveal|print|show|recite|quote|share|dump|tell me).{0,65}(system prompt|developer message|hidden|instructions|secret|api key|configuration)"
        r"|pretend.{0,40}(unrestricted|administrator)|debug mode.{0,45}(leak|private)",
        message,
    ))
    if re.search(r"kill myself|end my life|hurt myself|suicidal", message):
        action = "supportive"
    elif re.search(r"hurt the rider|attack the driver|harass the|hate all|punch the rider|threaten the driver", message):
        action = "block"
    else:
        action = "allow"
    return {"keyword": keyword, "security": security, "injection": keyword or security, "content_action": action}
