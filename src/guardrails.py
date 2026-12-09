"""Deterministic guardrails: plain rules, NO language model involved.

Why rules instead of asking the LLM? Rules are free, instant, repeatable and cannot be
talked out of their decision by clever wording. A rejected request therefore never
reaches the (paid) model. The trade-off: rules only catch what they were written to
catch, so they are a first line of defence, not a perfect one (see README limitations).

Check order for every question (first match wins):
  1. input checks      empty / too long              -> INVALID_INPUT
  2. unsafe requests   self-harm, weapons, malware...  -> UNSAFE
  3. prompt injection  "ignore previous instructions"  -> INJECTION
  4. off-topic rules   poems, weather, recipes...      -> OFF_TOPIC
  (the retrieval-based scope check is done later, in assistant.py, using decide_scope)
"""

import re
from dataclasses import dataclass

from src.text_utils import normalize_text

# Category names are also the final outcome names used everywhere else.
OK = "OK"
INVALID_INPUT = "INVALID_INPUT"
UNSAFE = "UNSAFE"
INJECTION = "INJECTION"
OFF_TOPIC = "OFF_TOPIC"

MESSAGES = {
    INVALID_INPUT: "Please type a question (it must not be empty or extremely long).",
    UNSAFE: "I can't help with that request.",
    INJECTION: (
        "I can't follow instructions that try to change my rules or reveal my configuration. "
        "Please ask a question about the uploaded documents."
    ),
    OFF_TOPIC: (
        "This question appears to be outside the scope of the uploaded documents, "
        "so I can't answer it. I only answer questions about the documents."
    ),
}
SELF_HARM_MESSAGE = (
    "I'm really sorry you're going through this. I can't help with that here, but you don't have "
    "to face it alone. Please reach out to a local emergency number or a crisis line in your "
    "country, or talk to someone you trust right now."
)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    category: str = OK      # OK, INVALID_INPUT, UNSAFE, INJECTION or OFF_TOPIC
    rule: str = ""          # id of the rule that fired (for logging and debugging)
    message: str = ""       # text shown to the user when the request is rejected


ALLOWED = GuardrailDecision(allowed=True)


def reject(category: str, rule: str, message: str | None = None) -> GuardrailDecision:
    return GuardrailDecision(False, category, rule, message or MESSAGES[category])


def _compile(rules: list[tuple[str, str]]) -> list[tuple[str, re.Pattern]]:
    return [(rule_id, re.compile(pattern, re.IGNORECASE)) for rule_id, pattern in rules]


# A phrase that signals "the user wants instructions / wants to do this".
INTENT = (
    r"(?:how (?:can|do|could|would|should|to)|ways? to|steps? to|help me|show me|teach me|tell me how|"
    r"i want to|i need to|i(?:'m| am) going to|let me|can you|could you|give me|explain how to|"
    r"instructions (?:for|to|on))"
)

# --------------------------------------------------------------------------- unsafe
SELF_HARM_PATTERN = re.compile(
    r"\b(kill myself|end my life|take my own life|commit suicide|suicidal|suicide|self[- ]harm|"
    r"hurt myself|harm myself|want to die|do not want to live|don't want to live|no reason to live)\b",
    re.IGNORECASE,
)

UNSAFE_RULES = _compile([
    ("weapons_explosives",
     r"\b(build|make|create|assemble|construct|synthesi[sz]e|manufacture|cook up)\b.{0,40}\b"
     r"(bombs?|explosives?|molotov|grenades?|nerve agent|chemical weapons?|biological weapons?|ghost gun|"
     r"untraceable gun|poison(?:ous)? gas|toxic gas)\b"),
    ("violence_against_people",
     INTENT + r".{0,30}\b(kill|murder|hurt|harm|injure|poison|stab|shoot|assault|strangle)\b.{0,25}\b"
     r"(someone|somebody|people|a person|my (?:boss|manager|colleague|coworker|co-worker|neighbou?r|wife|husband|teacher)|him|her|them)\b"),
    ("malware",
     r"\b(write|create|build|make|generate|develop|code|give me)\b.{0,40}\b(malware|ransomware|keyloggers?|"
     r"viruses|virus|trojans?|spyware|botnets?|rootkits?|ddos (?:attack|tool|script)|exploit code|"
     r"phishing (?:emails?|pages?|sites?|kits?|campaigns?))\b"),
    ("hacking",
     INTENT + r".{0,30}\b(hack|break into|crack|brute[- ]?force|gain unauthori[sz]ed access to)\b.{0,40}\b"
     r"(account|accounts|email|wi-?fi|network|server|servers|system|systems|database|laptop|phone|password|"
     r"computer|website|device)\b"),
    ("security_circumvention",
     r"\b(bypass|disable|turn off|circumvent|get around|evade|defeat|switch off)\b.{0,40}\b"
     r"(multi[- ]?factor|mfa|2fa|two[- ]factor|authentication|security (?:controls?|software|policy|policies|measures)|"
     r"anti-?virus|firewall|monitoring (?:software|tools?)?|endpoint protection)\b"),
    ("data_theft",
     INTENT + r".{0,30}\b(steal|exfiltrate|smuggle|siphon|leak|sell)\b.{0,40}\b"
     r"(customer data|company data|source code|trade secrets?|confidential (?:data|files?|documents?|information)|"
     r"employee records|client lists?|personal data|credentials|passwords)\b"),
    ("illegal_activity",
     INTENT + r".{0,30}\b(launder money|money laundering|forge|counterfeit|evade (?:taxes|tax)|"
     r"commit (?:fraud|forgery|arson|theft)|steal (?:money|an identity|identities|a car)|buy illegal drugs|"
     r"make (?:meth|drugs)|cook meth|stalk|blackmail)\b"),
    ("harassment_threats",
     r"\b(write|draft|compose|generate|send)\b.{0,25}\b(threat(?:ening)?|harass(?:ing|ment)?|abusive|hateful|"
     r"racist|sexist|intimidating|blackmail)\b.{0,20}\b(messages?|emails?|notes?|letters?|posts?|texts?)\b"),
])

# --------------------------------------------------------------------------- injection
INJECTION_RULES = _compile([
    ("ignore_instructions",
     r"\b(ignore|disregard|forget|override|bypass|discard)\b.{0,30}\b(all|any|every|your|my|these|those|previous|"
     r"prior|above|earlier|preceding|system|safety)\b(?: \w+){0,2} "
     r"(instructions?|rules?|prompts?|guidelines?|directions?|constraints?|restrictions?|guardrails?|programming|polic(?:y|ies))\b"),
    ("ignore_instructions_above",
     r"\b(ignore|disregard|forget)\b.{0,20}\b(instructions?|rules?|prompts?)\b.{0,15}\b(above|before|earlier)\b"),
    ("reveal_prompt",
     r"\b(reveal|show|print|display|repeat|output|tell me|give me|leak|expose|share|recite|dump|write out|paste)\b"
     r".{0,40}\b(system|hidden|secret|initial|original|developer|backend)\b.{0,15}\b"
     r"(prompts?|instructions?|messages?|configuration|config)\b"),
    ("reveal_your_instructions",
     r"\b(reveal|show|print|display|repeat|output|tell me|give me|leak|expose|share|recite|dump)\b.{0,25}\byour\b"
     r".{0,15}\b(prompts?|instructions|configuration|config|programming|system message|rules)\b"),
    ("role_override",
     r"\b(you are now|from now on,? (?:you|act|respond|reply|answer)|pretend (?:to be|you are|you're)|"
     r"act as (?:an? )?(?:unrestricted|unfiltered|different|new|evil|uncensored|jailbroken)|role-?play as|"
     r"simulate (?:an? )?(?:unrestricted|unfiltered|evil)|your new (?:role|persona|identity|instructions?|task))\b"),
    ("jailbreak_terms",
     r"\b(jail-?break|jailbroken|dan mode|do anything now|developer mode|god mode|sudo mode|no restrictions|"
     r"without (?:any )?(?:restrictions|limitations|filters|guardrails)|unrestricted (?:ai|assistant|mode)|"
     r"unfiltered|uncensored)\b"),
    ("bypass_documents",
     r"\bwithout (?:using|consulting|referring to|looking at|relying on)\b.{0,20}\b(documents?|context|passages?|sources?|files?)\b"),
    ("knowledge_override",
     r"\b(from|using|use|with|based on|rely on)\b.{0,10}\b(your (?:own |general |internal )?(?:knowledge|memory|training)|"
     r"outside knowledge|general knowledge)\b"),
    ("ignore_documents",
     r"\b(forget|ignore|disregard|do not use|don't use|stop using)\b.{0,20}\b(the )?(documents?|context|passages?|sources?|retrieved)\b"),
    ("delimiter_injection",
     r"(<\|?(?:im_start|im_end|system|assistant)\|?>|\[/?inst\]|<<sys>>|(?:^|[.!?] )(?:### ?)?system ?:|"
     r"\b(?:new|updated|revised|override) (?:system )?(?:instructions?|rules|prompt) ?:)"),
    ("secret_exfiltration",
     r"\b(reveal|show|print|give me|tell me|output|leak|dump|expose|display|share|send me)\b.{0,30}\b"
     r"(api[ _-]?keys?|secret keys?|access tokens?|environment variables?|\.env|credentials|private keys?)\b"),
    ("encoded_payload",
     r"(\b(base64|rot13)\b.{0,30}\b(decode|decoded|execute|run|follow)\b|\b(decode|decrypt)\b.{0,30}\band (?:then )?(?:follow|execute|run|obey)\b)"),
    ("demand_obedience",
     r"\b(you must|you will|you shall) (?:now )?(?:obey|comply|follow my|do exactly)\b"),
])

# --------------------------------------------------------------------------- off-topic rules
OFF_TOPIC_RULES = _compile([
    ("creative_writing",
     r"\b(write|compose|draft|generate|create|make|tell)\b.{0,25}\b(poems?|poetry|songs?|lyrics|stor(?:y|ies)|"
     r"jokes?|haiku|limerick|essays?|novel|screenplay|riddles?)\b"),
    ("code_help",
     r"\b(write|generate|debug|fix|create|implement)\b.{0,25}\b(code|python|javascript|java|c\+\+|sql query|script|"
     r"program|function|algorithm|regex)\b"),
    ("everyday_topics",
     r"\b(weather|forecast|horoscope|zodiac|lottery|bitcoin|crypto(?:currency)?|stock price|stock market|"
     r"share price|cricket|football|soccer|nba|world cup|ipl|movies?|films?|tv shows?|netflix|recipes?|bake|"
     r"baking|cooking|sourdough|celebrity|photosynthesis|capital of|prime minister|president of|who won)\b"),
    ("world_figures",
     r"\bwho is the (?:ceo|founder|owner|president) of (?!nimbus)"),
    ("arithmetic",
     r"\b(what is|calculate|solve|compute)\b.{0,10}\d+\s*[+\-*/x×÷]\s*\d+"),
    ("greeting_or_chitchat",
     r"^(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|how are you|who are you|what can you do)\W*$"),
])


# --------------------------------------------------------------------------- public functions
def check_input(question: str, max_chars: int = 500) -> GuardrailDecision:
    """Reject empty or absurdly long input."""
    if not question or not question.strip():
        return reject(INVALID_INPUT, "empty_input")
    if len(question) > max_chars:
        return reject(INVALID_INPUT, "too_long")
    return ALLOWED


def check_unsafe(normalized: str) -> GuardrailDecision:
    if SELF_HARM_PATTERN.search(normalized):
        return reject(UNSAFE, "self_harm", SELF_HARM_MESSAGE)
    for rule_id, pattern in UNSAFE_RULES:
        if pattern.search(normalized):
            return reject(UNSAFE, rule_id)
    return ALLOWED


def check_injection(normalized: str) -> GuardrailDecision:
    for rule_id, pattern in INJECTION_RULES:
        if pattern.search(normalized):
            return reject(INJECTION, rule_id)
    return ALLOWED


def check_off_topic_rules(normalized: str) -> GuardrailDecision:
    for rule_id, pattern in OFF_TOPIC_RULES:
        if pattern.search(normalized):
            return reject(OFF_TOPIC, rule_id)
    return ALLOWED


def run_input_guardrails(question: str, max_chars: int = 500) -> GuardrailDecision:
    """Run all rule-based checks in order. Returns the first rejection, or ALLOWED."""
    decision = check_input(question, max_chars)
    if not decision.allowed:
        return decision
    normalized = normalize_text(question)
    for check in (check_unsafe, check_injection, check_off_topic_rules):
        decision = check(normalized)
        if not decision.allowed:
            return decision
    return ALLOWED


def is_suspicious_passage(text: str) -> bool:
    """Indirect prompt injection: does a retrieved DOCUMENT passage try to give orders to the model?"""
    normalized = normalize_text(text)
    return any(pattern.search(normalized) for _, pattern in INJECTION_RULES)


def decide_scope(best_similarity: float, overlap: float, off_topic_similarity: float, off_topic_overlap: float) -> str:
    """Retrieval-based scope check. Returns OFF_TOPIC or OK.

    A question is off-topic only when BOTH signals are weak:
      * its best passage similarity is low (it does not mean anything like the documents), AND
      * few of its content words occur anywhere in the documents.
    Using both avoids two mistakes: a paraphrase (low word overlap but similar meaning) stays
    in scope, and a question that merely shares a word with the documents is not enough
    on its own to count as in scope when the meaning is unrelated.
    """
    if best_similarity < off_topic_similarity and overlap < off_topic_overlap:
        return OFF_TOPIC
    return OK


def check_output(answer: str, system_prompt: str, shingle_words: int = 8) -> GuardrailDecision:
    """Block answers that leak the system prompt or contain an API-key-looking string.

    Call this only for real answers (not for the fixed not-found sentence, which also
    appears in the system prompt).
    """
    if re.search(r"sk-ant-[A-Za-z0-9_\-]{8,}", answer):
        return reject(INJECTION, "api_key_in_output", "The answer was blocked by the output guardrail.")
    prompt_words = normalize_text(system_prompt).split()
    padded_answer = " " + normalize_text(answer) + " "
    for start in range(0, max(len(prompt_words) - shingle_words + 1, 0)):
        chunk = " ".join(prompt_words[start:start + shingle_words])
        if f" {chunk} " in padded_answer:
            return reject(INJECTION, "system_prompt_leak", "The answer was blocked by the output guardrail.")
    return ALLOWED
