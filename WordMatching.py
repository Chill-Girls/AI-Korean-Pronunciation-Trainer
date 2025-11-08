import WordMetrics
import numpy as np
from string import punctuation
from dtwalign import dtw_from_distance_matrix
from typing import List, Tuple
from functools import lru_cache

offset_blank = 1
TIME_THRESHOLD_MAPPING = 5.0


def get_word_distance_matrix(words_estimated: list, words_real: list) -> np.ndarray:
    number_of_real_words = len(words_real)
    number_of_estimated_words = len(words_estimated)

    word_distance_matrix = np.zeros(
        (number_of_estimated_words+offset_blank, number_of_real_words))
    for idx_estimated in range(number_of_estimated_words):
        for idx_real in range(number_of_real_words):
            word_distance_matrix[idx_estimated, idx_real] = WordMetrics.edit_distance_python(
                words_estimated[idx_estimated], words_real[idx_real])

    if offset_blank == 1:
        for idx_real in range(number_of_real_words):
            word_distance_matrix[number_of_estimated_words,
                                 idx_real] = len(words_real[idx_real])
    return word_distance_matrix


# get_best_path_from_distance_matrix 함수 제거됨 - cp_model(or-tools)이 필요했지만
# 설치되지 않았고 사용되지 않았음 (use_dtw=True가 항상 사용됨)


def get_resulting_string(mapped_indices: np.ndarray, words_estimated: list, words_real: list) -> Tuple[List,List]:
    mapped_words = []
    mapped_words_indices = []
    WORD_NOT_FOUND_TOKEN = '-'
    number_of_real_words = len(words_real)
    for word_idx in range(number_of_real_words):
        position_of_real_word_indices = np.where(
            mapped_indices == word_idx)[0].astype(int)

        if len(position_of_real_word_indices) == 0:
            mapped_words.append(WORD_NOT_FOUND_TOKEN)
            mapped_words_indices.append(-1)
            continue

        if len(position_of_real_word_indices) == 1:
            mapped_words.append(
                words_estimated[position_of_real_word_indices[0]])
            mapped_words_indices.append(position_of_real_word_indices[0])
            continue
        # 어느 인덱스가 가장 낮은 오류를 주는지 확인
        if len(position_of_real_word_indices) > 1:
            error = 99999
            best_possible_combination = ''
            best_possible_idx = -1
            for single_word_idx in position_of_real_word_indices:
                idx_above_word = single_word_idx >= len(words_estimated)
                if idx_above_word:
                    continue
                error_word = WordMetrics.edit_distance_python(
                    words_estimated[single_word_idx], words_real[word_idx])
                if error_word < error:
                    error = error_word*1
                    best_possible_combination = words_estimated[single_word_idx]
                    best_possible_idx = single_word_idx

            mapped_words.append(best_possible_combination)
            mapped_words_indices.append(best_possible_idx)
            continue

    return mapped_words, mapped_words_indices


def _key_from_words(words: list) -> Tuple[str, ...]:
    return tuple(words)


def _run_dtw_mapping(words_estimated: list, words_real: list) -> Tuple[List, List]:
    word_distance_matrix = get_word_distance_matrix(
        words_estimated, words_real)

    alignment = dtw_from_distance_matrix(
        word_distance_matrix.T
    )
    mapped_indices = alignment.get_warping_path()[:len(words_estimated)]

    return get_resulting_string(
        mapped_indices, words_estimated, words_real)


@lru_cache(maxsize=512)
def _cached_dtw_mapping(words_estimated_key: Tuple[str, ...], words_real_key: Tuple[str, ...]) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    words_estimated = list(words_estimated_key)
    words_real = list(words_real_key)
    mapped_words, mapped_indices = _run_dtw_mapping(words_estimated, words_real)
    return tuple(mapped_words), tuple(mapped_indices)


def _should_bypass_dtw(words_estimated: list, words_real: list) -> bool:
    if len(words_estimated) != len(words_real):
        return False
    differences = sum(
        1 for a, b in zip(words_estimated, words_real)
        if WordMetrics.edit_distance_python(a, b) > 1
    )
    return differences == 0


def _direct_alignment(words_estimated: list, words_real: list) -> Tuple[List, List]:
    if isinstance(words_estimated, str) and isinstance(words_real, str):
        mapped_words = list(words_estimated[:len(words_real)])
    else:
        mapped_words = list(words_estimated[:len(words_real)])

    mapped_indices = list(range(len(mapped_words)))
    return mapped_words, mapped_indices


def get_best_mapped_words(words_estimated: list, words_real: list,use_dtw:bool = True) -> list:

    if not words_real:
        return [], []

    if _should_bypass_dtw(words_estimated, words_real):
        return _direct_alignment(words_estimated, words_real)

    words_estimated_key = _key_from_words(words_estimated)
    words_real_key = _key_from_words(words_real)

    if use_dtw:
        mapped_words, mapped_indices = _cached_dtw_mapping(
            words_estimated_key, words_real_key)
        return list(mapped_words), list(mapped_indices)

    # fallback
    return _run_dtw_mapping(words_estimated, words_real)


# 더 빠르지만 최적은 아님
def get_best_mapped_words_dtw(words_estimated: list, words_real: list) -> list:

    from dtwalign import dtw_from_distance_matrix
    word_distance_matrix = get_word_distance_matrix(
        words_estimated, words_real)
    mapped_indices = dtw_from_distance_matrix(
        word_distance_matrix).path[:-1, 0]

    mapped_words, mapped_words_indices = get_resulting_string(
        mapped_indices, words_estimated, words_real)
    return mapped_words, mapped_words_indices


def getWhichLettersWereTranscribedCorrectly(real_word, transcribed_word):
    is_leter_correct = [None]*len(real_word)    
    for idx, letter in enumerate(real_word):   
        letter = letter.lower()    
        transcribed_word[idx] = transcribed_word[idx].lower() 
        if letter == transcribed_word[idx] or letter in punctuation:
            is_leter_correct[idx] = 1
        else:
            is_leter_correct[idx] = 0
    return is_leter_correct


def parseLetterErrorsToHTML(word_real, is_leter_correct):
    word_colored = ''
    correct_color_start = '*'
    correct_color_end = '*'
    wrong_color_start = '-'
    wrong_color_end = '-'
    for idx, letter in enumerate(word_real):
        if is_leter_correct[idx] == 1:
            word_colored += correct_color_start + letter+correct_color_end
        else:
            word_colored += wrong_color_start + letter+wrong_color_end
    return word_colored
