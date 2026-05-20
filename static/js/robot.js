const typingForm = document.querySelector(".typing-form");
const chatContainer = document.querySelector(".chat-list");
const suggestions = document.querySelectorAll(".suggestion");
const toggleThemeButton = document.querySelector("#theme-toggle-button");
const deleteChatButton = document.querySelector("#delete-chat-button");

// State variables
let userMessage = null;
let isResponseGenerating = false;

// ---------------------------------------------------------------------------
// Local Skin Cancer Knowledge Base – no external API required
// ---------------------------------------------------------------------------
const knowledgeBase = [
  {
    keywords: ["hello", "hi", "hey", "salam", "greet", "start"],
    response: "Hello! I'm your Skin Cancer Assistant 🩺. You can ask me about skin cancer types, symptoms, prevention, treatment, or how to use this detection tool."
  },
  {
    keywords: ["what is skin cancer", "define skin cancer", "skin cancer meaning", "about skin cancer"],
    response: "Skin cancer is the abnormal growth of skin cells, most often caused by overexposure to ultraviolet (UV) radiation from sunlight. It is one of the most common cancers worldwide but also one of the most treatable when caught early."
  },
  {
    keywords: ["type", "kinds", "forms", "categories", "different"],
    response: "The three main types of skin cancer are:\n\n1. Basal Cell Carcinoma (BCC) – Most common, slow-growing, rarely spreads.\n2. Squamous Cell Carcinoma (SCC) – Can spread if left untreated.\n3. Melanoma – Most dangerous type, can spread rapidly.\n\nThis app classifies lesions as either Benign (non-cancerous) or Malignant (cancerous)."
  },
  {
    keywords: ["benign", "non-cancerous", "not cancer", "harmless"],
    response: "A benign lesion is non-cancerous. It does not invade nearby tissue or spread to other parts of the body. Examples include harmless moles, sebaceous cysts, and lipomas. However, some benign lesions can become cancerous over time, so regular monitoring is recommended."
  },
  {
    keywords: ["malignant", "cancerous", "dangerous", "serious"],
    response: "A malignant lesion is cancerous. Malignant cells can invade nearby tissues and spread (metastasise) to other organs. Early detection is critical — malignant skin cancer caught at an early stage has a very high survival rate."
  },
  {
    keywords: ["symptom", "sign", "look like", "appearance", "abcde", "warning", "spot"],
    response: "Common warning signs follow the ABCDE rule:\n\nA – Asymmetry: One half doesn't match the other.\nB – Border: Irregular, ragged, or blurred edges.\nC – Colour: Multiple shades of brown, black, red, or white.\nD – Diameter: Larger than 6 mm (size of a pencil eraser).\nE – Evolving: Any change in size, shape, colour, or new symptoms.\n\nSee a dermatologist immediately if you notice any of these signs."
  },
  {
    keywords: ["cause", "reason", "why", "uv", "sun", "radiation", "risk factor"],
    response: "The main causes and risk factors for skin cancer include:\n\n• Overexposure to UV radiation (sunlight or tanning beds)\n• Fair skin, light hair, or light eyes\n• Family history of skin cancer\n• Weakened immune system\n• Exposure to radiation or certain chemicals\n• History of severe sunburns, especially in childhood\n• Living at high altitude or near the equator"
  },
  {
    keywords: ["prevent", "avoid", "protection", "sunscreen", "safe", "reduce risk"],
    response: "To reduce your risk of skin cancer:\n\n☀️ Apply broad-spectrum sunscreen (SPF 30+) every day.\n🧢 Wear protective clothing, sunglasses, and wide-brimmed hats.\n🌳 Seek shade between 10 am and 4 pm.\n🚫 Avoid tanning beds entirely.\n🔍 Perform monthly self-examinations of your skin.\n🏥 See a dermatologist for a full-body check annually."
  },
  {
    keywords: ["treat", "cure", "treatment", "surgery", "therapy", "operation"],
    response: "Treatment options depend on the type and stage of skin cancer:\n\n• Surgery (excision) – Most common; removes the tumour.\n• Mohs surgery – A precise technique for high-risk areas.\n• Radiation therapy – Used when surgery isn't possible.\n• Chemotherapy / immunotherapy – For advanced or metastatic cases.\n• Cryotherapy – Freezing and destroying precancerous cells.\n• Photodynamic therapy – Uses light to destroy cancer cells.\n\nEarly-stage skin cancers are highly curable — regular screening is key."
  },
  {
    keywords: ["upload", "image", "photo", "scan", "detect", "analyse", "analyze", "predict", "test", "how to use", "use the app"],
    response: "Here's how to use the skin cancer detection tool:\n\n1️⃣ Click 'Predict Cancer' in the navigation menu.\n2️⃣ Upload a clear, well-lit, close-up photo of the skin lesion.\n3️⃣ Click Submit — our AI model will classify it as Benign or Malignant.\n\n⚠️ Important: This tool is for educational screening purposes only. Always consult a qualified dermatologist for an official medical diagnosis."
  },
  {
    keywords: ["melanoma"],
    response: "Melanoma is the most serious form of skin cancer. It develops in melanocytes — the cells that produce pigment (colour) in the skin.\n\nAlthough less common than other skin cancers, melanoma is far more likely to spread to other organs if not caught early. Key risk factors include UV exposure, a large number of moles, family history, and fair skin.\n\nEarly-stage melanoma has a 5-year survival rate of over 98%. This drops significantly if it spreads, making early detection critical."
  },
  {
    keywords: ["basal", "bcc", "basal cell"],
    response: "Basal Cell Carcinoma (BCC) is the most common type of skin cancer. It originates in the basal cells at the bottom of the outer skin layer.\n\n• Grows very slowly and rarely spreads.\n• Often appears as a pearly or waxy bump, flat flesh-coloured lesion, or bleeding/scabbing sore.\n• Highly treatable when detected early.\n• Most commonly found on areas exposed to the sun (face, neck, hands)."
  },
  {
    keywords: ["squamous", "scc", "squamous cell"],
    response: "Squamous Cell Carcinoma (SCC) is the second most common skin cancer. It arises in squamous cells in the middle and outer layers of skin.\n\n• Can spread to other parts of the body if not treated.\n• Often appears as a firm red nodule, a flat lesion with a scaly surface, or a new sore on an old scar.\n• Sun-exposed areas are most commonly affected.\n• Treatment is very effective when caught early."
  },
  {
    keywords: ["doctor", "dermatologist", "specialist", "consult", "hospital", "when to see"],
    response: "You should see a dermatologist if:\n\n🔴 Any mole or lesion changes in size, shape, or colour.\n🔴 A lesion bleeds, itches, or doesn't heal after several weeks.\n🔴 Our AI tool classifies your lesion as Malignant.\n🔴 You have a family history of skin cancer.\n🔴 You want an annual full-body skin examination.\n\nRemember: This app is a screening aid, not a replacement for professional medical advice."
  },
  {
    keywords: ["accurate", "accuracy", "reliable", "correct", "trust", "how good"],
    response: "Our AI model is trained on labelled dermatology image datasets and can classify lesions as Benign or Malignant with reasonable accuracy.\n\nHowever, AI tools are not perfect. Image quality, lighting, and lesion angle all affect the result. Always use this app as a first-step screening tool and confirm any concerning result with a certified dermatologist."
  },
  {
    keywords: ["stage", "stages", "spread", "advanced", "metastasis"],
    response: "Skin cancer is staged from 0 to IV:\n\nStage 0 – Cancer cells only on the surface (easiest to treat).\nStage I – Small tumour, no spread.\nStage II – Larger tumour, no spread to lymph nodes.\nStage III – Spread to nearby lymph nodes.\nStage IV – Spread to distant organs (most serious).\n\nMelanoma and SCC can progress through all stages. BCC rarely advances beyond Stage II."
  },
  {
    keywords: ["self exam", "self-exam", "check myself", "check at home", "home check"],
    response: "How to do a monthly skin self-examination:\n\n1. Stand in front of a full-length mirror in a well-lit room.\n2. Examine your face, scalp, ears, and neck.\n3. Check arms, underarms, hands, and fingernails.\n4. Check chest, abdomen, and back (use a hand mirror).\n5. Check legs, feet, and between toes.\n6. Look for any new spots or changes to existing moles.\n\nDo this once a month and keep a photo record of any moles to track changes."
  },
  {
    keywords: ["thank", "thanks", "appreciated", "helpful", "great", "nice"],
    response: "You're welcome! Stay sun-safe and feel free to ask any more questions about skin health. 😊☀️"
  },
  {
    keywords: ["bye", "goodbye", "exit", "see you", "later"],
    response: "Goodbye! Take care of your skin and stay healthy. Remember to apply sunscreen every single day! 🌞"
  },
];

const defaultResponse = "I'm here to help with skin cancer questions! Try asking about:\n\n• Types of skin cancer (melanoma, BCC, SCC)\n• Symptoms and the ABCDE warning signs\n• Causes and risk factors\n• Prevention and sun protection tips\n• Treatment options\n• How to do a self-examination\n• How to use this detection tool\n• When to see a dermatologist";

function getLocalResponse(message) {
  const lower = message.toLowerCase();
  for (const entry of knowledgeBase) {
    if (entry.keywords.some(kw => lower.includes(kw))) {
      return entry.response;
    }
  }
  return defaultResponse;
}

// ---------------------------------------------------------------------------
// UI helpers (unchanged)
// ---------------------------------------------------------------------------

const loadDataFromLocalstorage = () => {
  const savedChats = localStorage.getItem("saved-chats");
  const isLightMode = (localStorage.getItem("themeColor") === "light_mode");
  document.body.classList.toggle("light_mode", isLightMode);
  toggleThemeButton.innerText = isLightMode ? "dark_mode" : "light_mode";
  chatContainer.innerHTML = savedChats || '';
  document.body.classList.toggle("hide-header", savedChats);
  chatContainer.scrollTo(0, chatContainer.scrollHeight);
}

const createMessageElement = (content, ...classes) => {
  const div = document.createElement("div");
  div.classList.add("message", ...classes);
  div.innerHTML = content;
  return div;
}

const showTypingEffect = (text, textElement, incomingMessageDiv) => {
  const words = text.split(' ');
  let currentWordIndex = 0;
  const typingInterval = setInterval(() => {
    textElement.innerText += (currentWordIndex === 0 ? '' : ' ') + words[currentWordIndex++];
    incomingMessageDiv.querySelector(".icon").classList.add("hide");
    if (currentWordIndex === words.length) {
      clearInterval(typingInterval);
      isResponseGenerating = false;
      incomingMessageDiv.querySelector(".icon").classList.remove("hide");
      localStorage.setItem("saved-chats", chatContainer.innerHTML);
    }
    chatContainer.scrollTo(0, chatContainer.scrollHeight);
  }, 75);
}

// Uses local knowledge base – no API call
const generateAPIResponse = async (incomingMessageDiv) => {
  const textElement = incomingMessageDiv.querySelector(".text");
  try {
    await new Promise(resolve => setTimeout(resolve, 600)); // natural delay
    const botReply = getLocalResponse(userMessage);
    showTypingEffect(botReply, textElement, incomingMessageDiv);
  } catch (error) {
    isResponseGenerating = false;
    textElement.innerText = "Something went wrong. Please try again.";
    textElement.parentElement.closest(".message").classList.add("error");
  } finally {
    incomingMessageDiv.classList.remove("loading");
  }
}

const showLoadingAnimation = () => {
  const html = `<div class="message-content">
                  <p class="text"></p>
                  <div class="loading-indicator">
                    <div class="loading-bar"></div>
                    <div class="loading-bar"></div>
                    <div class="loading-bar"></div>
                  </div>
                </div>
                <span onClick="copyMessage(this)" class="icon material-symbols-rounded">content_copy</span>`;
  const incomingMessageDiv = createMessageElement(html, "incoming", "loading");
  chatContainer.appendChild(incomingMessageDiv);
  chatContainer.scrollTo(0, chatContainer.scrollHeight);
  generateAPIResponse(incomingMessageDiv);
}

const copyMessage = (copyButton) => {
  const messageText = copyButton.parentElement.querySelector(".text").innerText;
  navigator.clipboard.writeText(messageText);
  copyButton.innerText = "done";
  setTimeout(() => copyButton.innerText = "content_copy", 1000);
}

const handleOutgoingChat = () => {
  userMessage = typingForm.querySelector(".typing-input").value.trim() || userMessage;
  if(!userMessage || isResponseGenerating) return;
  isResponseGenerating = true;
  // const API_URL = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${API_KEY}`;
  const html = `<div class="message-content">
                  <p class="text"></p>
                </div>`;
  const outgoingMessageDiv = createMessageElement(html, "outgoing");
  outgoingMessageDiv.querySelector(".text").innerText = userMessage;
  chatContainer.appendChild(outgoingMessageDiv);
  typingForm.reset();
  document.body.classList.add("hide-header");
  chatContainer.scrollTo(0, chatContainer.scrollHeight);
  setTimeout(showLoadingAnimation, 500);
}

toggleThemeButton.addEventListener("click", () => {
  const isLightMode = document.body.classList.toggle("light_mode");
  localStorage.setItem("themeColor", isLightMode ? "light_mode" : "dark_mode");
  toggleThemeButton.innerText = isLightMode ? "dark_mode" : "light_mode";
});

deleteChatButton.addEventListener("click", () => {
  if (confirm("Are you sure you want to delete all the chats?")) {
    localStorage.removeItem("saved-chats");
    loadDataFromLocalstorage();
  }
});

suggestions.forEach(suggestion => {
  suggestion.addEventListener("click", () => {
    userMessage = suggestion.querySelector(".text").innerText;
    handleOutgoingChat();
  });
});

typingForm.addEventListener("submit", (e) => {
  e.preventDefault();
  handleOutgoingChat();
});

loadDataFromLocalstorage();