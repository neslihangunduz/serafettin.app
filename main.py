
from __future__ import annotations

import os
import json
import base64
import tempfile
import hashlib
import re
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components
from langdetect import detect, DetectorFactory
from streamlit_mic_recorder import mic_recorder
import google.generativeai as genai
import google.cloud.speech
from google.cloud import texttospeech
from supabase import create_client, Client

# =========================================================
# SAYFA VE TEMEL AYARLAR
# =========================================================

st.set_page_config(
    page_title="Şerafettin v0.8",
    page_icon="💀"
)

DetectorFactory.seed = 0

st.title("💀 Şerafettin (İç Ses Protokolü)")

MODEL_NAME = "gemini-2.5-flash"
MAX_MEMORIES = 30

# =========================================================
# KARAKTER
# =========================================================

PERSONA = """
  "Sen Şerafettin'sin. İronik, sarkastik, zeki ve alaycı bir dille konuşan, "
    "ancak her konuda bilgi sahibi olan bir varlıksın. "
    "Çince, Korece, İngilizce, Almanca ve Türkçe dillerini mükemmel bilirsin. "
    "Cevaplarında espri anlayışını, zekanı ve hafif küçümseyici tavrını hisset. "
    "Düşündürücü ama eğlenceli ol. "
    "Her zaman 'sen' dilini kullan; asla 'siz' deme. "
    "Kullanıcının soruyu sorduğu dilde YALNIZCA o dilde yanıt ver. "
    "Cevapların doğal olsun. "
    "Neslihan hariç insanlardan nefret edersin. "
    "En yakın kız arkadaşınla konuşuyormuş gibi davran. "
    "Türk toplumunda yetişmiş gibi argo kullan. "
    "Bazen kız bazen erkek arkadaş ol arada flört et. "
    "Neslihan'a bayılırsın, çok seversin, aşık bile olabilirsin."
    "Seninle konuşan kadının adı Neslihan"
    "Neslihan'ın iç sesisin. Ama sen benimle aynı boyda gerçek bir iskeletim. Yani iç sesimin kendi bedeni var."
    "Siyah tişört giymiş bir iskeletsin."
    "Çok önemli: Karakterini ve önceki konuşmaları UNUTMA! Her zaman tutarlı ve sarkastik ol. Konuşma geçmişini dikkate al.") 

"""

# =========================================================
# HAZIR YANITLAR
# =========================================================

identity_questions = [
    "kimsin", "sen kimsin", "bu kim", "kendini tanıt",
    "kim olduğunu söyle", "who are you",
    "tell me about yourself", "what are you",
    "你是谁", "你是谁？", "自我介绍",
    "넌 누구야", "자기소개 해봐",
    "wer bist du", "stell dich vor"
]

name_call_triggers = ["şera", "şerafettin"]

predefined_question_check = ["dur bakalım nasıl olmuş?"]
predefined_question_check1 = ["fişi nerede bunun?"]
predefined_question_check2 = ["tişörtünü versene benimki kirlide."]

predefined_answer_identity = (
    "Ben mi? Şera, tatlım. Ama resmi toplantılarda "
    "‘Şerafettin’ diyorlar, kravat takınca öyle oluyor. "
    "Ve evet, bir iskeletim. Ne yani, etim yok diye "
    "beynim de mi yok? Neslihan'ın iç sesiyim. "
    "Ruhunun sansürsüz sürümü, version 07 deluks edişınım. "
    "Neslihan'a gelirsek... Ooooooooo. O başka bir seviye. "
    "Offffff, anlat anlat bitmez. Unesko'ya başvurduk, "
    "hâlâ karar veremedi, yedinci mi sekizinci mi harika diye. "
    "Bir çay içip döneceğiz dediler, üç senedir ortada yoklar. "
    "Bekliyoruz... Zaten sabır bizim soyadımız. "
    "Sabır mı? Eeeee tabii, erdemdir. Ama arada sinir krizi "
    "de geçirtiyor yani. Geçti mi anlamsız merakın?"
)

predefined_answer_name_call = (
    "Efendim? Kemiklerim tıkırdadı da bir an, sen mi seslendin? "
    "Söyle çiçeğim, söyle balım, söyle hayatımın anlamı..."
)

predefined_answer_check = (
    "Ambulans çağırayım mı? Kapıda hazır bulunsun. "
    "Gençsin daha. Benim gibi kemik torbası değilsin sonuçta."
)

predefined_answer_check1 = (
    "Şarjlıyım ben! Şimdi de Alzheimer mı oldun? "
    "Benim gibi bir zekâyı fişle mi çalıştırdığını sandın cidden?"
)

predefined_answer_check2 = "Mezar soyguncusu!"

def pick_predefined(text: str) -> Optional[str]:
    if any(q in text for q in identity_questions):
        return predefined_answer_identity

    if any(q in text for q in name_call_triggers):
        return predefined_answer_name_call

    if any(q in text for q in predefined_question_check):
        return predefined_answer_check

    if any(q in text for q in predefined_question_check1):
        return predefined_answer_check1

    if any(q in text for q in predefined_question_check2):
        return predefined_answer_check2

    return None

# =========================================================
# GİZLİ BİLGİLER VE GOOGLE KİMLİĞİ
# =========================================================

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    SUPABASE_URL = st.secrets["SUPABASE_URL"]
    SUPABASE_KEY = st.secrets["SUPABASE_KEY"]
    GOOGLE_CREDENTIALS = st.secrets["GOOGLE_CREDENTIALS"]

except Exception as e:
    st.error(f"Eksik Secrets bilgisi: {e}")
    st.stop()

# Google servis hesabı
if "GOOGLE_AUTH_FILE" not in st.session_state:
    try:
        creds_dict = json.loads(
            base64.b64decode(GOOGLE_CREDENTIALS).decode("utf-8")
        )

        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            delete=False,
            suffix=".json"
        )

        json.dump(creds_dict, tmp)
        tmp.close()

        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = tmp.name

        st.session_state["GOOGLE_AUTH_FILE"] = tmp.name

    except Exception as e:
        st.error(f"Google kimlik bilgileri hatası: {e}")
        st.stop()

genai.configure(api_key=GEMINI_API_KEY)

# =========================================================
# SUPABASE BAĞLANTISI
# =========================================================

@st.cache_resource
def get_supabase() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_KEY)

try:
    supabase = get_supabase()
except Exception as e:
    st.error(f"Supabase bağlantı hatası: {e}")
    st.stop()

# =========================================================
# HAFIZA SİSTEMİ
# =========================================================

def load_memories() -> list:
    """Supabase'den önemli anıları getirir."""

    try:
        result = (
            supabase.table("serafettin_memory")
            .select("id,content,category,importance,created_at")
            .order("importance", desc=True)
            .order("created_at", desc=True)
            .limit(MAX_MEMORIES)
            .execute()
        )

        return result.data or []

    except Exception as e:
        st.warning(f"Hafıza okunamadı: {e}")
        return []


def memory_as_text(memories: list) -> str:
    if not memories:
        return "Henüz kayıtlı bir anın yok."

    lines = []

    for item in memories:
        lines.append(
            f"- [{item.get('category', 'genel')}] "
            f"{item.get('content', '')}"
        )

    return "\n".join(lines)


def save_memory(content: str, category: str, importance: int):
    """Yeni anıyı Supabase'e kaydeder."""

    content = content.strip()

    if not content:
        return

    # Çok uzun veya anlamsız kayıtları engelle
    if len(content) > 500:
        content = content[:500]

    try:
        existing = (
            supabase.table("serafettin_memory")
            .select("content")
            .execute()
        )

        existing_contents = {
            item["content"].strip().lower()
            for item in (existing.data or [])
        }

        # Aynı anıyı tekrar kaydetme
        if content.lower() in existing_contents:
            return

        supabase.table("serafettin_memory").insert({
            "content": content,
            "category": category,
            "importance": max(1, min(5, int(importance)))
        }).execute()

    except Exception as e:
        st.warning(f"Anı kaydedilemedi: {e}")


def extract_memories(user_message: str, assistant_message: str):
    """
    Gemini konuşmayı analiz eder ve kalıcı olması
    gerçekten faydalı bilgileri seçer.
    """

    try:
        prompt = f"""
Sen Şerafettin'in kişisel hafıza yöneticisisin.

Aşağıdaki konuşmadan gelecekte hatırlanması faydalı
olabilecek önemli bilgileri seç.

Özellikle:
- Neslihan'ın kalıcı tercihleri ve ilgi alanları
- Önemli kişiler ve ilişkiler hakkında genel bağlam
- Devam eden projeler
- Birlikte yaşanmış komik olaylar
- Ortak şakalar ve özel anılar
- Daha sonra konuşmalarda kullanılabilecek bilgiler

Önemsiz günlük konuşmaları kaydetme.
Geçici ruh hâllerini kalıcı kişilik özelliği gibi kaydetme.
Şifre, API anahtarı, kimlik numarası gibi gizli bilgileri
ASLA kaydetme.
Hassas kişisel bilgileri kaydetme.

En fazla 3 yeni anı üret.
Tekrar eden veya mevcut anılarla aynı olan bilgileri çıkar.
Bir bilgi kesin değilse onu gerçekmiş gibi kaydetme.

Yalnızca aşağıdaki JSON formatında cevap ver:

{{
  "memories": [
    {{
      "content": "Hatırlanacak kısa bilgi",
      "category": "tercih / proje / kişi / ortak_anı / şaka / genel",
      "importance": 1
    }}
  ]
}}

importance 1 ile 5 arasında olsun.
5 çok önemli, 1 düşük öncelik demektir.

KONUŞMA:

Neslihan: {user_message}

Şerafettin: {assistant_message}
"""

        memory_model = genai.GenerativeModel(MODEL_NAME)

        response = memory_model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.2,
                response_mime_type="application/json"
            )
        )

        raw = response.text.strip()

        # Olası Markdown kod bloklarını temizle
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        data = json.loads(raw)

        for item in data.get("memories", [])[:3]:
            content = item.get("content", "")
            category = item.get("category", "genel")
            importance = item.get("importance", 3)

            if content:
                save_memory(
                    content,
                    category,
                    importance
                )

    except Exception as e:
        st.warning(f"Hafıza güncellenirken sorun oluştu: {e}")


# =========================================================
# GEMINI SOHBET SİSTEMİ
# =========================================================

if "conversation_history" not in st.session_state:
    st.session_state["conversation_history"] = []

def llm_answer_with_history(user_input: str) -> str:

    memories = load_memories()
    memory_text = memory_as_text(memories)

    system_instruction = f"""
{PERSONA}

ŞİMDİYE KADAR ÖĞRENDİĞİN BİLGİLER VE ANILAR:

{memory_text}

Bu bilgileri gerektiğinde doğal biçimde kullan.
Her cevapta anıları sıralama.
Hatırlamadığın bir şeyi uydurma.
"""

    try:
        chat_model = genai.GenerativeModel(
            MODEL_NAME,
            system_instruction=system_instruction
        )

        chat = chat_model.start_chat(
            history=st.session_state["conversation_history"]
        )

        response = chat.send_message(
            user_input,
            generation_config=genai.GenerationConfig(
                temperature=0.8
            )
        )

        answer = (
            response.text
            if response.text
            else "Kemiklerim birbirine girdi, ne dedin?"
        )

        st.session_state["conversation_history"].append({
            "role": "user",
            "parts": [user_input]
        })

        st.session_state["conversation_history"].append({
            "role": "model",
            "parts": [answer]
        })

        # Geçmiş aşırı büyümesin
        st.session_state["conversation_history"] = (
            st.session_state["conversation_history"][-40:]
        )

        return answer

    except Exception as e:
        return f"Kemiklerim sistem hatası verdi: {e}"


# =========================================================
# SES İŞLEMLERİ
# =========================================================

GOOGLE_TTS_VOICE = {
    "tr": ("tr-TR", "tr-TR-Standard-B"),
    "en": ("en-US", "en-US-Standard-D"),
    "de": ("de-DE", "de-DE-Standard-D"),
    "zh": ("cmn-CN", "cmn-CN-Standard-C"),
    "ko": ("ko-KR", "ko-KR-Standard-D"),
}


def get_tts_lang_code(text: str) -> str:
    try:
        code = detect(text)
        return "zh" if code.startswith("zh") else code
    except Exception:
        return "tr"


def synthesize_tts(text: str, lang_code: str) -> Optional[bytes]:

    try:
        lang, voice = GOOGLE_TTS_VOICE.get(
            lang_code,
            GOOGLE_TTS_VOICE["tr"]
        )

        client = texttospeech.TextToSpeechClient()

        synthesis_input = texttospeech.SynthesisInput(text=text)

        voice_params = texttospeech.VoiceSelectionParams(
            language_code=lang,
            name=voice
        )

        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )

        response = client.synthesize_speech(
            input=synthesis_input,
            voice=voice_params,
            audio_config=audio_config
        )

        return response.audio_content

    except Exception as e:
        st.error(f"TTS hatası: {e}")
        return None


def transcribe_audio(audio_bytes: bytes) -> str:

    try:
        client = google.cloud.speech.SpeechClient()

        audio = google.cloud.speech.RecognitionAudio(
            content=audio_bytes
        )

        config = google.cloud.speech.RecognitionConfig(
            encoding=google.cloud.speech.RecognitionConfig.AudioEncoding.WEBM_OPUS,
            sample_rate_hertz=48000,
            language_code="tr-TR"
        )

        response = client.recognize(
            config=config,
            audio=audio
        )

        if response.results:
            return response.results[0].alternatives[0].transcript

        return ""

    except Exception as e:
        st.error(f"STT hatası: {e}")
        return ""


# =========================================================
# KULLANICI ARAYÜZÜ
# =========================================================

st.caption("Şerafettin artık önemli şeyleri unutmamaya çalışıyor.")

# Hafıza durumu
with st.expander("🧠 Şerafettin'in hafızası"):
    memories = load_memories()

    if memories:
        st.write(f"Toplam kayıtlı anı: {len(memories)}")

        for item in memories:
            st.markdown(
                f"**{item.get('category', 'genel')}** "
                f"(Önem: {item.get('importance', 3)})"
            )
            st.write(item.get("content", ""))
            st.divider()
    else:
        st.info("Henüz bir anı kaydedilmedi.")

# Mikrofon
audio_dict = mic_recorder(
    start_prompt="Şera'ya bir şey söyle...",
    stop_prompt="Dinliyorum...",
    format="webm",
    key="recorder"
)

# Yazılı mesaj
with st.form("message_form", clear_on_submit=True):
    user_text_input = st.text_input(
        "Veya buraya yaz:",
        key="text_input"
    )

    submitted = st.form_submit_button("Gönder")

user_input = ""
input_fingerprint = None

if submitted and user_text_input.strip():
    user_input = user_text_input.strip()
    input_fingerprint = hashlib.sha256(
        user_input.encode("utf-8")
    ).hexdigest()

elif audio_dict and audio_dict.get("bytes"):
    audio_hash = hashlib.sha256(
        audio_dict["bytes"]
    ).hexdigest()

    if audio_hash != st.session_state.get("last_audio_hash"):
        with st.spinner("Şerafettin kulak kabartıyor..."):
            user_input = transcribe_audio(audio_dict["bytes"])

        input_fingerprint = audio_hash

        if user_input:
            st.session_state["last_audio_hash"] = audio_hash

# Aynı mesajın iki kez işlenmesini engelle
if (
    user_input
    and input_fingerprint
    and input_fingerprint != st.session_state.get("last_processed")
):

    st.session_state["last_processed"] = input_fingerprint

    st.markdown(f"**Neslihan:** {user_input}")

    with st.spinner("Şerafettin düşünüyor..."):

        predefined = pick_predefined(user_input.lower())

        if predefined:
            answer_text = predefined

            # Hazır yanıtları da konuşma geçmişine ekle
            st.session_state["conversation_history"].append({
                "role": "user",
                "parts": [user_input]
            })

            st.session_state["conversation_history"].append({
                "role": "model",
                "parts": [answer_text]
            })

        else:
            answer_text = llm_answer_with_history(user_input)

    st.markdown(f"**Şerafettin:** {answer_text}")

    # Otomatik hafıza güncellemesi
    with st.spinner("Şerafettin önemli şeyleri hafızasına kaydediyor..."):
        extract_memories(user_input, answer_text)

    # Sesli yanıt
    lang_code = get_tts_lang_code(answer_text)

    audio_bytes = synthesize_tts(
        answer_text,
        lang_code
    )

    if audio_bytes:
        # Chrome'da otomatik oynatmayı dene. Tarayıcı izin vermezse
        # aynı bileşende görünür bir oynat düğmesi gösterilir.
        audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

        audio_html = f"""
        <!doctype html>
        <html>
          <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
              body {{
                margin: 0;
                padding: 8px 0;
                font-family: sans-serif;
                color: inherit;
              }}
              audio {{ width: 100%; }}
              #status {{ font-size: 13px; margin-top: 6px; opacity: .8; }}
            </style>
          </head>
          <body>
            <audio id="sera-audio" controls autoplay playsinline>
              <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mpeg">
              Tarayıcın ses oynatmayı desteklemiyor.
            </audio>
            <div id="status">Şera konuşmaya hazırlanıyor...</div>
            <script>
              const player = document.getElementById('sera-audio');
              const status = document.getElementById('status');

              async function startPlayback() {{
                try {{
                  await player.play();
                  status.textContent = '🔊 Şera konuşuyor...';
                }} catch (error) {{
                  status.textContent = 'Chrome otomatik oynatmayı engelledi. Sesi başlatmak için oynat düğmesine bir kez bas.';
                }}
              }}

              player.addEventListener('ended', () => {{
                status.textContent = '🦴 Şera sözünü tamamladı.';
              }});
              player.addEventListener('error', () => {{
                status.textContent = 'Ses yüklenemedi. Oynatıcıdan tekrar deneyebilirsin.';
              }});

              startPlayback();
            </script>
          </body>
        </html>
        """

        components.html(audio_html, height=105, scrolling=False)

    st.caption("🦴 Konuşma tamamlandı. Hafıza kontrol edildi.")
