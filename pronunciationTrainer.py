"""
한국어 발음 트레이너 - 핵심 평가 로직

녹음된 오디오를 처리하고, Whisper ASR을 사용하여 전사하며,
IPA 음소로 변환하고, 발음 정확도를 계산합니다.
"""
import torch
import numpy as np
import models as mo
import WordMetrics
import WordMatching as wm
import ModelInterfaces as mi
import AIModels
import RuleBasedModels
from string import punctuation
import time
from threading import Lock


_TRAINER_CACHE = {}
_TRAINER_CACHE_LOCK = Lock()


def getTrainer(language: str, enable_noise_reduction: bool = None,
               vad_aggressiveness: str = None, model_size: str = None):
    """
    발음 트레이너 인스턴스를 생성합니다.
    
    Args:
        language: 언어 코드 ('ko'만 지원)
        enable_noise_reduction: 노이즈 감소 활성화 여부 (None이면 config.py에서 읽음)
        vad_aggressiveness: VAD 민감도 (None이면 config.py에서 읽음)
        model_size: Whisper 모델 크기 (None이면 config.py에서 읽음)
    
    Returns:
        PronunciationTrainer 인스턴스
    """
    # 설정 파일에서 기본값 가져오기
    try:
        import config
        cfg = config.get_config()
        # None인 파라미터만 config에서 읽어옴 (명시적으로 전달된 값은 우선순위가 높음)
        if enable_noise_reduction is None:
            enable_noise_reduction = cfg.get('enable_noise_reduction', True)
        if vad_aggressiveness is None:
            vad_aggressiveness = cfg.get('vad_aggressiveness', "moderate")
        if model_size is None:
            model_size = cfg.get('model_size', "small")
    except ImportError:
        # config.py가 없으면 하드코딩된 기본값 사용
        if enable_noise_reduction is None:
            enable_noise_reduction = True
        if vad_aggressiveness is None:
            vad_aggressiveness = "moderate"
        if model_size is None:
            model_size = "small"

    cache_key = (
        language,
        bool(enable_noise_reduction),
        vad_aggressiveness,
        model_size
    )

    with _TRAINER_CACHE_LOCK:
        cached_trainer = _TRAINER_CACHE.get(cache_key)
        if cached_trainer is not None:
            return cached_trainer

        asr_model = mo.getASRModel(
            language,
            use_whisper=True,
            use_faster_whisper=True,
            model_size=model_size,
            enable_noise_reduction=enable_noise_reduction,
            vad_aggressiveness=vad_aggressiveness
        )

        if language == 'ko':
            phonem_converter = RuleBasedModels.KoreanPhonemConverter()
        else:
            raise ValueError('한국어만 지원됩니다')

        trainer = PronunciationTrainer(
            asr_model, phonem_converter)

        _TRAINER_CACHE[cache_key] = trainer

    return trainer


class PronunciationTrainer:
    current_transcript: str
    current_ipa: str

    current_recorded_audio: torch.Tensor
    current_recorded_transcript: str
    current_recorded_word_locations: list
    current_recorded_intonations: torch.tensor
    current_words_pronunciation_accuracy = []
    categories_thresholds = np.array([80, 60, 59])

    sampling_rate = 16000

    def __init__(self, asr_model: mi.IASRModel, word_to_ipa_coverter: mi.ITextToPhonemModel) -> None:
        self.asr_model = asr_model
        self.ipa_converter = word_to_ipa_coverter

    def getTranscriptAndWordsLocations(self, audio_length_in_samples: int):

        audio_transcript = self.asr_model.getTranscript()
        return audio_transcript, []

    def getWordsRelativeIntonation(self, Audio: torch.tensor, word_locations: list):
        intonations = torch.zeros((len(word_locations), 1))
        intonation_fade_samples = 0.3*self.sampling_rate
        print(intonations.shape)
        for word in range(len(word_locations)):
            intonation_start = int(np.maximum(
                0, word_locations[word][0]-intonation_fade_samples))
            intonation_end = int(np.minimum(
                Audio.shape[1]-1, word_locations[word][1]+intonation_fade_samples))
            intonations[word] = torch.sqrt(torch.mean(
                Audio[0][intonation_start:intonation_end]**2))

        intonations = intonations/torch.mean(intonations)
        return intonations

    ##################### ASR 함수 ###########################

    def processAudioForGivenText(self, recordedAudio: torch.Tensor = None, real_text=None):

        recording_transcript, recording_ipa, _ = self.getAudioTranscript(
            recordedAudio)

        real_and_transcribed_words, real_and_transcribed_words_ipa, mapped_words_indices = self.matchSampleAndRecordedWords(
            real_text, recording_transcript)

        pronunciation_accuracy, current_words_pronunciation_accuracy = self.getPronunciationAccuracy(
            real_and_transcribed_words)  # _ipa 사용

        pronunciation_categories = self.getWordsPronunciationCategory(
            current_words_pronunciation_accuracy)

        result = {'recording_transcript': recording_transcript,
                  'real_and_transcribed_words': real_and_transcribed_words,
                  'recording_ipa': recording_ipa,
                  'real_and_transcribed_words_ipa': real_and_transcribed_words_ipa, 'pronunciation_accuracy': pronunciation_accuracy,
                  'pronunciation_categories': pronunciation_categories}

        return result

    def getAudioTranscript(self, recordedAudio: torch.Tensor = None):
        current_recorded_audio = recordedAudio

        current_recorded_audio = self.preprocessAudio(
            current_recorded_audio)

        self.asr_model.processAudio(current_recorded_audio)

        current_recorded_transcript, current_recorded_word_locations = self.getTranscriptAndWordsLocations(
            current_recorded_audio.shape[1])
        current_recorded_ipa = self.ipa_converter.convertToPhonem(
            current_recorded_transcript)

        return current_recorded_transcript, current_recorded_ipa, current_recorded_word_locations

    ##################### ASR 함수 종료 ###########################

    ##################### 평가 함수 ###########################
    def matchSampleAndRecordedWords(self, real_text, recorded_transcript):
        words_estimated = recorded_transcript.split()

        if real_text is None:
            words_real = self.current_transcript[0].split()
        else:
            words_real = real_text.split()

        mapped_words, mapped_words_indices = wm.get_best_mapped_words(
            words_estimated, words_real)

        real_and_transcribed_words = []
        real_and_transcribed_words_ipa = []
        for word_idx in range(len(words_real)):
            if word_idx >= len(mapped_words)-1:
                mapped_words.append('-')
            real_and_transcribed_words.append(
                (words_real[word_idx],    mapped_words[word_idx]))
            real_and_transcribed_words_ipa.append((self.ipa_converter.convertToPhonem(words_real[word_idx]),
                                                   self.ipa_converter.convertToPhonem(mapped_words[word_idx])))
        return real_and_transcribed_words, real_and_transcribed_words_ipa, mapped_words_indices

    def getPronunciationAccuracy(self, real_and_transcribed_words_ipa) -> float:
        total_mismatches = 0.
        number_of_phonemes = 0.
        current_words_pronunciation_accuracy = []
        for pair in real_and_transcribed_words_ipa:

            real_without_punctuation = self.removePunctuation(pair[0]).lower()
            number_of_word_mismatches = WordMetrics.edit_distance_python(
                real_without_punctuation, self.removePunctuation(pair[1]).lower())
            total_mismatches += number_of_word_mismatches
            number_of_phonemes_in_word = len(real_without_punctuation)
            number_of_phonemes += number_of_phonemes_in_word

            current_words_pronunciation_accuracy.append(float(
                number_of_phonemes_in_word-number_of_word_mismatches)/number_of_phonemes_in_word*100)

        percentage_of_correct_pronunciations = (
            number_of_phonemes-total_mismatches)/number_of_phonemes*100

        percentage_of_correct_pronunciations = np.maximum(
            percentage_of_correct_pronunciations, 0.0)

        return np.round(percentage_of_correct_pronunciations), current_words_pronunciation_accuracy

    def removePunctuation(self, word: str) -> str:
        return ''.join([char for char in word if char not in punctuation])

    def getWordsPronunciationCategory(self, accuracies) -> list:
        categories = []

        for accuracy in accuracies:
            categories.append(
                self.getPronunciationCategoryFromAccuracy(accuracy))

        return categories

    def getPronunciationCategoryFromAccuracy(self, accuracy) -> int:
        return np.argmin(abs(self.categories_thresholds-accuracy))

    def preprocessAudio(self, audio: torch.tensor) -> torch.tensor:
        audio = audio-torch.mean(audio)
        audio = audio/torch.max(torch.abs(audio))
        return audio
