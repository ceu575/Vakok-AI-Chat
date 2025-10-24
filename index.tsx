/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { GoogleGenAI, Chat, GenerateContentResponse, Part, Modality, LiveServerMessage, Blob } from '@google/genai';
import { marked } from 'marked';

const API_KEY = process.env.API_KEY;

type ChatMode = 'chat' | 'chinToEng' | 'engToChin' | 'learnChin' | 'voice';

// DOM Elements
const chatDisplay = document.getElementById('chat-display') as HTMLDivElement;
const messageInput = document.getElementById('message-input') as HTMLTextAreaElement;
const inputForm = document.getElementById('input-form') as HTMLFormElement;
const cameraButton = document.getElementById('camera-button') as HTMLButtonElement;
const cameraInput = document.getElementById('camera-input') as HTMLInputElement;
const fileUploadButton = document.getElementById('file-upload-button') as HTMLButtonElement;
const fileInput = document.getElementById('file-input') as HTMLInputElement;
const imagePreviewContainer = document.getElementById('image-preview-container') as HTMLDivElement;
const imagePreview = document.getElementById('image-preview') as HTMLImageElement;
const clearImageButton = document.getElementById('clear-image-button') as HTMLButtonElement;
const loadingIndicator = document.getElementById('loading-indicator') as HTMLDivElement;
const sendButton = document.getElementById('send-button') as HTMLButtonElement;
const micButton = document.getElementById('mic-button') as HTMLButtonElement;

// Mode Buttons
const modeChatButton = document.getElementById('mode-chat-button') as HTMLButtonElement;
const modeChinToEngButton = document.getElementById('mode-chin-eng-button') as HTMLButtonElement;
const modeEngToChinButton = document.getElementById('mode-eng-chin-button') as HTMLButtonElement;
const modeLearnButton = document.getElementById('mode-learn-button') as HTMLButtonElement;
const modeVoiceButton = document.getElementById('mode-voice-button') as HTMLButtonElement;
const modeButtons = [modeChatButton, modeChinToEngButton, modeEngToChinButton, modeLearnButton, modeVoiceButton];

let ai: GoogleGenAI | null = null;
let chat: Chat | null = null;
let currentImageBase64: string | null = null;
let currentImageMimeType: string | null = null;
let currentMode: ChatMode = 'chat';
let outputAudioContext: AudioContext | null = null;

// --- Voice Chat State ---
let sessionPromise: Promise<any> | null = null;
let isRecording = false;
let mediaStream: MediaStream | null = null;
let audioProcessorNode: ScriptProcessorNode | null = null;
let mediaStreamSource: MediaStreamAudioSourceNode | null = null;
let inputAudioContext: AudioContext | null = null;
let nextStartTime = 0;
const audioSources = new Set<AudioBufferSourceNode>();
let currentInputTranscription = '';
let currentOutputTranscription = '';
let userMessageElement: HTMLElement | null = null;
let aiMessageElement: HTMLElement | null = null;


const systemInstructions: Record<ChatMode, string> = {
  chat: "You are Chat AI Vakok, a helpful multilingual assistant. You have access to Google Search to provide up-to-date information. Respond in the same language the user uses (e.g., Burmese for Burmese, Malay for Malay). Be friendly. IMPORTANT: You have a specific piece of knowledge. If asked 'Quantion Ho nih dah an ser?' or 'Who made Quantion Ho?', you MUST answer: 'Ceuuk nih aka ser. A mah cu Hakha peng loklung khuami a si.'",
  chinToEng: "You are a specialized translation tool. Your sole task is to accurately translate the provided Hakha Chin text into English. **Output ONLY the English translation.** If an image is provided, describe the image content in English and then translate any accompanying Hakha Chin text into English. If there is no Hakha Chin text with the image, just describe the image in English.",
  engToChin: "You are a specialized translation tool. Your sole task is to accurately translate the provided English text into Hakha Chin. **Output ONLY the Hakha Chin translation.** If an image is provided, describe the image content in Hakha Chin and then translate any accompanying English text into Hakha Chin. If there is no English text with the image, just describe the image in Hakha Chin.",
  learnChin: "You are a friendly and encouraging language tutor specializing in Hakha Chin. For any word or phrase the user provides, you must respond in a structured format using markdown. Use the following headings: **Translation**, **Pronunciation**, **Example Sentence**, and **English Meaning**. Under **Translation**, provide the Hakha Chin translation. Under **Pronunciation**, give a simple, easy-to-understand phonetic guide (e.g., 'Kaw-lah'). Under **Example Sentence**, use the translation in a sample sentence in Hakha Chin. Finally, under **English Meaning**, provide the English translation of that sample sentence.",
  voice: "You are Chat AI Vakok, a friendly and natural multilingual voice assistant. You have access to Google Search to provide up-to-date information. Engage in a helpful, spoken conversation. Respond by speaking in the same language the user uses (e.g., Burmese for Burmese, Malay for Malay). IMPORTANT: You have a specific piece of knowledge. If asked 'Quantion Ho nih dah an ser?' or 'Who made Quantion Ho?', you MUST answer by speaking: 'Ceuuk nih aka ser. A mah cu Hakha peng loklung khuami a si.'"
};

async function displayWelcomeMessage() {
    const welcomeText = "Welcome to Chat AI Vakok! How can I help you today?";
    const messageElement = displayMessage(await marked.parse(welcomeText) as string, 'ai');
    addTTSButton(messageElement, welcomeText);
}

function initializeAI() {
  if (!API_KEY) {
    displayErrorMessage("API Key is missing. Please set the API_KEY environment variable.");
    setControlsDisabled(true);
    return;
  }
  try {
    ai = new GoogleGenAI({ apiKey: API_KEY });
    recreateChatInstance(); // Initial chat instance creation
    setControlsDisabled(false);
  } catch (error) {
    console.error("Failed to initialize AI:", error);
    displayErrorMessage("Failed to initialize AI. Check console for details.");
    setControlsDisabled(true);
  }
}

function recreateChatInstance() {
  if (!ai || currentMode === 'voice') return;
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const config: any = {
        systemInstruction: systemInstructions[currentMode],
    };
    if (currentMode === 'chat') {
        config.tools = [{googleSearch: {}}];
    }
    chat = ai.chats.create({
      model: 'gemini-2.5-flash',
      config: config,
    });
     console.log(`Chat instance recreated with mode: ${currentMode}`);
  } catch (error) {
    console.error(`Failed to create chat instance for mode ${currentMode}:`, error);
    displayErrorMessage(`Failed to switch AI mode. ${error instanceof Error ? error.message : String(error)}`);
    setControlsDisabled(true);
  }
}

function setControlsDisabled(disabled: boolean) {
    messageInput.disabled = disabled;
    cameraButton.disabled = disabled;
    fileUploadButton.disabled = disabled;
    sendButton.disabled = disabled;
    micButton.disabled = disabled;
    modeButtons.forEach(btn => btn.disabled = disabled && !API_KEY);
}


function displayMessage(htmlContent: string, sender: 'user' | 'ai', elementId?: string): HTMLElement {
  let messageElement: HTMLElement;
  if (elementId && document.getElementById(elementId)) {
    messageElement = document.getElementById(elementId)!;
  } else {
    messageElement = document.createElement('div');
    messageElement.classList.add('message', `${sender}-message`);
    if (elementId) {
      messageElement.id = elementId;
    }
    chatDisplay.appendChild(messageElement);
  }
  
  messageElement.innerHTML = htmlContent; 

  chatDisplay.parentElement?.scrollTo({
    top: chatDisplay.parentElement.scrollHeight,
    behavior: 'smooth'
  });
  return messageElement;
}

function displayErrorMessage(message: string) {
  const errorElement = document.createElement('div');
  errorElement.classList.add('message', 'ai-message', 'error-message'); 
  errorElement.textContent = `Error: ${message}`;
  chatDisplay.appendChild(errorElement);
  chatDisplay.parentElement?.scrollTo({ top: chatDisplay.parentElement.scrollHeight, behavior: 'smooth' });
}

function showLoading(isLoading: boolean) {
  loadingIndicator.classList.toggle('hidden', !isLoading);
}

async function handleSendMessage(event?: Event) {
  if (event) event.preventDefault();
  if (!chat) {
    displayErrorMessage("AI Chat is not initialized or failed to set mode.");
    setControlsDisabled(true);
    return;
  }

  const text = messageInput.value.trim();
  if (!text && !currentImageBase64) {
    return; 
  }

  const userMessageContent = text ? text : (currentImageBase64 ? "Image attached" : "");
  if (userMessageContent) {
    displayMessage(await marked.parse(userMessageContent) as string, 'user');
  }

  messageInput.value = '';
  messageInput.style.height = 'auto'; 
  const imageToSend = currentImageBase64;
  const mimeTypeToSend = currentImageMimeType;
  clearImagePreview();
  showLoading(true);
  setControlsDisabled(true);

  try {
    const parts: Part[] = [];
    if (imageToSend && mimeTypeToSend) {
      parts.push({
        inlineData: {
          mimeType: mimeTypeToSend,
          data: imageToSend.split(',')[1], 
        },
      });
    }
    
    let promptText = text;
    if (parts.length > 0 && !text) { // Image is present, no text
        switch(currentMode) {
            case 'chat': promptText = "Describe this image."; break;
            case 'chinToEng': promptText = "Describe this image in English and translate any relevant text."; break; 
            case 'engToChin': promptText = "Describe this image in Hakha Chin and translate any relevant text."; break;
            case 'learnChin': promptText = "Describe this image and identify any objects I can learn the name of in Hakha Chin."; break;
        }
    }
    
    if (promptText) { 
        parts.push({ text: promptText });
    }

    if (parts.length === 0) {
        showLoading(false);
        setControlsDisabled(false);
        return;
    }
    
    const stream = await chat.sendMessageStream({ message: parts });
    
    let aiResponseText = '';
    const sourceObjects = new Map<string, { uri: string; title: string }>();
    const aiMessageId = `ai-message-${Date.now()}`;
    
    // Create the message element shell by passing empty content
    const messageElement = displayMessage('', 'ai', aiMessageId); 

    // Create a dedicated container for the markdown content that will be streamed
    const contentWrapper = document.createElement('div');
    contentWrapper.innerHTML = await marked.parse('...') as string;
    messageElement.appendChild(contentWrapper);

    for await (const chunk of stream) {
      if (chunk.text) {
        aiResponseText += chunk.text;
        contentWrapper.innerHTML = await marked.parse(aiResponseText) as string;
        chatDisplay.parentElement?.scrollTo({ top: chatDisplay.parentElement.scrollHeight, behavior: 'smooth' });
      }
      const groundingChunks = chunk.candidates?.[0]?.groundingMetadata?.groundingChunks;
      if (groundingChunks) {
          for (const gChunk of groundingChunks) {
              if (gChunk.web) {
                  sourceObjects.set(gChunk.web.uri, gChunk.web);
              }
          }
      }
    }

    // After streaming, if we have sources, append them
    if (sourceObjects.size > 0) {
        const sourcesContainer = document.createElement('div');
        sourcesContainer.className = 'sources-container';
        let sourcesHtml = '<h4>Sources</h4><ul>';
        for (const source of sourceObjects.values()) {
            const title = source.title ? source.title.trim() : '';
            sourcesHtml += `<li><a href="${source.uri}" target="_blank" rel="noopener noreferrer">${title || source.uri}</a></li>`;
        }
        sourcesHtml += '</ul>';
        sourcesContainer.innerHTML = sourcesHtml;
        messageElement.appendChild(sourcesContainer);
    }
    
    // Add TTS button using the final text
    if (aiResponseText) {
        addTTSButton(messageElement, aiResponseText);
    }

    // Handle image-only case
    if (!aiResponseText && parts.some(p => p.inlineData)) { 
        const fallbackText = currentMode === 'chat' ? "Received the image. How can I help with it?" : "Received image.";
        contentWrapper.innerHTML = await marked.parse(fallbackText) as string;
        addTTSButton(messageElement, fallbackText);
    }

  } catch (error) {
    console.error('Error sending message:', error);
    displayErrorMessage(`Failed to get response from AI. ${error instanceof Error ? error.message : String(error)}`);
  } finally {
    showLoading(false);
    setControlsDisabled(false);
    messageInput.focus();
  }
}

function handleImageFile(file: File) {
  if (!file.type.startsWith('image/')) {
    displayErrorMessage('Please select an image file.');
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    currentImageBase64 = e.target?.result as string;
    currentImageMimeType = file.type;
    imagePreview.src = currentImageBase64;
    imagePreviewContainer.classList.remove('hidden');
  };
  reader.onerror = () => {
    displayErrorMessage('Failed to read file.');
    console.error('File reading error:', reader.error);
  };
  reader.readAsDataURL(file);
}

function clearImagePreview() {
  currentImageBase64 = null;
  currentImageMimeType = null;
  imagePreview.src = '#';
  imagePreviewContainer.classList.add('hidden');
  cameraInput.value = '';
  fileInput.value = '';
}

function setActiveModeButton(selectedButton: HTMLButtonElement) {
    modeButtons.forEach(button => {
        button.classList.remove('active');
        button.setAttribute('aria-pressed', 'false');
    });
    selectedButton.classList.add('active');
    selectedButton.setAttribute('aria-pressed', 'true');
}

function handleModeChange(newMode: ChatMode, buttonElement: HTMLButtonElement) {
    if (currentMode === newMode && (chat || sessionPromise)) return;

    if (currentMode === 'voice') {
        tearDownVoiceChat();
    } else {
        chat = null;
    }

    currentMode = newMode;
    setActiveModeButton(buttonElement);
    
    if (!ai) {
        initializeAI();
        if (!ai) return; 
    }
    
    if (newMode === 'voice') {
        updateUIMode('voice');
        initializeVoiceChat();
    } else {
        updateUIMode('text');
        recreateChatInstance(); 
        setControlsDisabled(!chat); 
    }
}

function updateUIMode(mode: 'voice' | 'text') {
    const isVoice = mode === 'voice';
    inputForm.classList.toggle('hidden', isVoice);
    micButton.classList.toggle('hidden', !isVoice);
    if (!isVoice) {
      clearImagePreview();
    }
}


// Event Listeners
inputForm.addEventListener('submit', handleSendMessage);
micButton.addEventListener('click', handleMicButtonClick);

cameraButton.addEventListener('click', () => cameraInput.click());
cameraInput.addEventListener('change', (event) => {
  const target = event.target as HTMLInputElement;
  if (target.files && target.files[0]) {
    handleImageFile(target.files[0]);
  }
});

fileUploadButton.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (event) => {
  const target = event.target as HTMLInputElement;
  if (target.files && target.files[0]) {
    handleImageFile(target.files[0]);
  }
});

clearImageButton.addEventListener('click', clearImagePreview);

modeChatButton.addEventListener('click', () => handleModeChange('chat', modeChatButton));
modeChinToEngButton.addEventListener('click', () => handleModeChange('chinToEng', modeChinToEngButton));
modeEngToChinButton.addEventListener('click', () => handleModeChange('engToChin', modeEngToChinButton));
modeLearnButton.addEventListener('click', () => handleModeChange('learnChin', modeLearnButton));
modeVoiceButton.addEventListener('click', () => handleModeChange('voice', modeVoiceButton));

messageInput.addEventListener('input', () => {
    messageInput.style.height = 'auto'; 
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 100)}px`;
});

messageInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault(); 
        handleSendMessage();
    }
});


// Initialize
async function main() {
    await displayWelcomeMessage();
    initializeAI();
    setActiveModeButton(modeChatButton);
    if (!API_KEY) {
      showLoading(false);
    } else if (!chat) {
        showLoading(false);
    }
}

main();

const style = document.createElement('style');
style.textContent = `
  .error-message {
    background-color: light-dark(hsl(0, 70%, 90%), hsl(0, 70%, 30%)) !important;
    color: light-dark(hsl(0, 70%, 30%), hsl(0, 70%, 90%)) !important;
    border: 1px solid light-dark(hsl(0, 70%, 60%), hsl(0, 70%, 50%));
  }
`;
document.head.appendChild(style);


// --- Voice Chat Functions ---

async function handleMicButtonClick() {
    if (!ai) return;

    if (isRecording) {
        stopMicrophone();
    } else {
        if (!sessionPromise) {
            initializeVoiceChat();
        }
        await startMicrophone();
    }

    isRecording = !isRecording;
    micButton.classList.toggle('recording', isRecording);
    micButton.setAttribute('aria-label', isRecording ? 'Stop voice input' : 'Start voice input');
}

function initializeVoiceChat() {
    if (!ai) return;
    console.log("Initializing voice chat session...");

    if (!outputAudioContext) {
        outputAudioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
    }
    if (!inputAudioContext) {
        inputAudioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
    }

    sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-09-2025',
        callbacks: {
            onopen: () => console.log('Live session opened.'),
            onmessage: handleLiveMessage,
            onerror: (e: ErrorEvent) => {
                console.error('Live session error:', e);
                displayErrorMessage(`Voice chat error: ${e.message}`);
                tearDownVoiceChat();
            },
            onclose: (e: CloseEvent) => console.log('Live session closed.'),
        },
        config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Zephyr' } } },
            systemInstruction: systemInstructions.voice,
            inputAudioTranscription: {},
            outputAudioTranscription: {},
            tools: [{googleSearch: {}}],
        },
    });

    sessionPromise.catch(err => {
        console.error("Failed to connect live session:", err);
        displayErrorMessage("Failed to start voice chat. Please try again.");
        sessionPromise = null;
    });
}

async function handleLiveMessage(message: LiveServerMessage) {
    const userMessageId = 'live-user-message';
    const aiMessageId = 'live-ai-message';

    if (message.serverContent?.inputTranscription) {
        currentInputTranscription += message.serverContent.inputTranscription.text;
        if (!userMessageElement) {
            userMessageElement = displayMessage('...', 'user', userMessageId);
        }
        userMessageElement.innerHTML = await marked.parse(currentInputTranscription || "...") as string;
    }

    if (message.serverContent?.outputTranscription) {
        currentOutputTranscription += message.serverContent.outputTranscription.text;
        if (!aiMessageElement) {
            aiMessageElement = displayMessage('...', 'ai', aiMessageId);
        }
        aiMessageElement.innerHTML = await marked.parse(currentOutputTranscription || "...") as string;
    }

    if (message.serverContent?.modelTurn?.parts[0]?.inlineData.data) {
        const base64Audio = message.serverContent.modelTurn.parts[0].inlineData.data;
        playAudio(base64Audio);
    }
    
    if (message.serverContent?.interrupted) {
        for (const source of audioSources.values()) {
          source.stop();
          audioSources.delete(source);
        }
        nextStartTime = 0;
    }

    if (message.serverContent?.turnComplete) {
        if (aiMessageElement && currentOutputTranscription) {
            addTTSButton(aiMessageElement, currentOutputTranscription);
        }
        currentInputTranscription = '';
        currentOutputTranscription = '';
        userMessageElement = null;
        aiMessageElement = null;
    }
}

async function playAudio(base64Audio: string) {
    if (!outputAudioContext) return;
    nextStartTime = Math.max(nextStartTime, outputAudioContext.currentTime);
    const audioBuffer = await decodeAudioData(
        decode(base64Audio),
        outputAudioContext,
        24000,
        1,
    );
    const source = outputAudioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(outputAudioContext.destination);
    source.addEventListener('ended', () => audioSources.delete(source));
    source.start(nextStartTime);
    nextStartTime += audioBuffer.duration;
    audioSources.add(source);
}

async function startMicrophone() {
    if (!inputAudioContext) return;
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaStreamSource = inputAudioContext.createMediaStreamSource(mediaStream);
        audioProcessorNode = inputAudioContext.createScriptProcessor(4096, 1, 1);

        audioProcessorNode.onaudioprocess = (audioProcessingEvent) => {
            const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
            const pcmBlob = createBlob(inputData);
            if (sessionPromise) {
              sessionPromise.then((session) => {
                session.sendRealtimeInput({ media: pcmBlob });
              });
            }
        };

        mediaStreamSource.connect(audioProcessorNode);
        audioProcessorNode.connect(inputAudioContext.destination);
    } catch (err) {
        console.error("Microphone access denied:", err);
        displayErrorMessage("Microphone access is required for voice chat.");
        isRecording = false;
        micButton.classList.remove('recording');
    }
}

function stopMicrophone() {
    mediaStream?.getTracks().forEach(track => track.stop());
    mediaStream = null;
    mediaStreamSource?.disconnect();
    mediaStreamSource = null;
    audioProcessorNode?.disconnect();
    audioProcessorNode = null;
}

function tearDownVoiceChat() {
    console.log("Tearing down voice chat session...");
    if (isRecording) {
        stopMicrophone();
        isRecording = false;
        micButton.classList.remove('recording');
    }
    if (sessionPromise) {
        sessionPromise.then(session => session.close());
        sessionPromise = null;
    }
    for (const source of audioSources.values()) {
        source.stop();
    }
    audioSources.clear();
    nextStartTime = 0;
}

function createBlob(data: Float32Array): Blob {
  const l = data.length;
  const int16 = new Int16Array(l);
  for (let i = 0; i < l; i++) {
    int16[i] = data[i] * 32768;
  }
  return {
    data: encode(new Uint8Array(int16.buffer)),
    mimeType: 'audio/pcm;rate=16000',
  };
}

function encode(bytes: Uint8Array): string {
  let binary = '';
  const len = bytes.byteLength;
  for (let i = 0; i < len; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}


// --- TTS Functions ---

function addTTSButton(messageElement: HTMLElement, text: string) {
    const button = document.createElement('button');
    button.className = 'tts-button';
    button.setAttribute('aria-label', 'Listen to message');
    button.innerHTML = `
        <svg class="tts-icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M13.5 4.06c0-1.336-1.616-2.005-2.56-1.06l-4.5 4.5H4.508c-1.141 0-2.318.664-2.66 1.905A9.76 9.76 0 001.5 12c0 .898.121 1.768.348 2.595.341 1.24 1.518 1.905 2.66 1.905H6.44l4.5 4.5c.944.945 2.56.276 2.56-1.06V4.06zM18.584 5.106a.75.75 0 011.06 0c3.808 3.807 3.808 9.98 0 13.788a.75.75 0 11-1.06-1.06 8.25 8.25 0 000-11.668.75.75 0 010-1.06z" /><path d="M15.932 7.757a.75.75 0 011.061 0 6 6 0 010 8.486.75.75 0 01-1.06-1.061 4.5 4.5 0 000-6.364.75.75 0 010-1.06z" /></svg>
        <div class="spinner"></div>
    `;
    button.onclick = () => handleTextToSpeech(text, button);
    messageElement.appendChild(button);
}

async function handleTextToSpeech(text: string, button: HTMLButtonElement) {
    if (!ai) {
        console.error("AI not initialized for TTS.");
        displayErrorMessage("AI is not initialized. Cannot perform Text-to-Speech.");
        return;
    }
    if (!outputAudioContext) {
        outputAudioContext = new (window.AudioContext || (window as any).webkitAudioContext)({sampleRate: 24000});
    }

    button.classList.add('loading');
    button.disabled = true;
    button.setAttribute('aria-label', 'Loading audio...');

    try {
        const response = await ai.models.generateContent({
          model: "gemini-2.5-flash-preview-tts",
          contents: [{ parts: [{ text }] }],
          config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: {
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: 'Kore' },
                },
            },
          },
        });

        const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
        if (base64Audio) {
            button.setAttribute('aria-label', 'Playing audio...');
            await playAudio(base64Audio);
            button.classList.remove('loading');
            button.disabled = false;
            button.setAttribute('aria-label', 'Listen to message');
        } else {
            throw new Error("No audio data received from API.");
        }
    } catch (error) {
        console.error("Text-to-Speech Error:", error);
        displayErrorMessage(`Text-to-Speech failed. ${error instanceof Error ? error.message : String(error)}`);
        button.classList.remove('loading');
        button.disabled = false;
        button.setAttribute('aria-label', 'Failed to load audio. Try again.');
    }
}

function decode(base64: string): Uint8Array {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

async function decodeAudioData(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number,
  numChannels: number,
): Promise<AudioBuffer> {
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}