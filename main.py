#ЭТО ДЛЯ ОБРАБОТКИ НЕСКОЛЬКИМИ БОТАМИ СРАЗУ
import logging
import hashlib
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import requests
import json
import time
import boto3
from PIL import Image
import io
import os
import re
import shutil
from datetime import datetime, timedelta
from selenium.common.exceptions import InvalidSessionIdException, WebDriverException, StaleElementReferenceException, NoSuchElementException, ElementClickInterceptedException, TimeoutException
import urllib3
from transformers import CLIPProcessor, CLIPModel
import torch
import numpy as np
import argparse

# Подавляем предупреждения InsecureRequestWarning
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('moderation.log', mode='a', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Конфигурация
LOGIN_URL = ""
CHECK_URL = ""
LOGIN = ""
PASSWORD = ""
OPENAI_API_KEY = ""
CSV_FILE = "rejected_profiles.csv"
UPDATE_INTERVAL = 7 * 24 * 60 * 60  # Одна неделя в секундах
EXPIRY_INTERVAL = 7 * 24 * 60 * 60  # Одна неделя для истечения срока ID
AWS_ACCESS_KEY_ID = ""
AWS_SECRET_ACCESS_KEY = ""
AWS_REGION = "us-east-1"

# Стоимость API
GPT4O_INPUT_COST_PER_MILLION = 5.0
GPT4O_OUTPUT_COST_PER_MILLION = 15.0
REKOGNITION_COST_PER_CALL = 0.001

# Статистика
stats = {
    "total_profiles_processed": 0,
    "processed": 0,
    "rejected_by_regex": 0,
    "rejected_by_gpt": 0,
    "rejected_by_images": 0,
    "rejected_by_yandex": 0,
    "gpt4o_input_tokens": 0,
    "gpt4o_output_tokens": 0,
    "rekognition_calls": 0,
    "gpt4o_cost": 0.0,
    "rekognition_cost": 0.0
}

# Настройка Chrome
chrome_options = Options()
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--no-sandbox")
chrome_options.add_argument("--disable-dev-shm-usage")
chrome_options.add_argument("--ignore-certificate-errors")
chrome_options.add_argument('--disable-blink-features=AutomationControlled')
chrome_options.add_experimental_option('excludeSwitches', ['enable-automation'])
chrome_options.add_argument('user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36')

# Инициализация WebDriver
driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)
wait_short = WebDriverWait(driver, 3)
wait_long = WebDriverWait(driver, 8)

# Инициализация клиента AWS Rekognition
rekognition = boto3.client(
    'rekognition',
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY
)

# Инициализация CLIP модели
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
logger.info("CLIP модель загружена.")

# Множество для отслеживания проверенных ID профилей
checked_profile_ids = set()
rejected_ids = set()
description_cache = {}

def save_page_source(filename_prefix="error_page"):
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f"{filename_prefix}_{timestamp}.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        logger.info(f"HTML страницы сохранён в {filename_prefix}_{timestamp}.html")
    except Exception as e:
        logger.error(f"Ошибка сохранения HTML страницы: {str(e)}")

def print_stats():
    logger.info("\n=== Статистика обработки ===")
    logger.info(f"Всего обработано анкет: {stats['total_profiles_processed']}")
    logger.info(f"Обработано заявок: {stats['processed']}")
    logger.info(f"Отклонено по регулярным выражениям: {stats['rejected_by_regex']}")
    logger.info(f"Отклонено по проверке GPT-4o: {stats['rejected_by_gpt']}")
    logger.info(f"Отклонено из-за фотографий (Rekognition): {stats['rejected_by_images']}")
    logger.info(f"Отклонено из-за фейковых фото (Яндекс): {stats['rejected_by_yandex']}")
    logger.info(f"Входные токены GPT-4o: {stats['gpt4o_input_tokens']}")
    logger.info(f"Выходные токены GPT-4o: {stats['gpt4o_output_tokens']}")
    logger.info(f"Вызовы Rekognition: {stats['rekognition_calls']}")
    logger.info(f"Стоимость GPT-4o: ${stats['gpt4o_cost']:.6f}")
    logger.info(f"Стоимость Rekognition: ${stats['rekognition_cost']:.6f}")
    logger.info(f"Общая стоимость: ${(stats['gpt4o_cost'] + stats['rekognition_cost']):.6f}")
    logger.info("==========================\n")

def init_csv():
    if not os.path.exists(CSV_FILE):
        pd.DataFrame(columns=['Profile_ID', 'Timestamp']).to_csv(CSV_FILE, index=False, encoding='utf-8')

def load_rejected_ids():
    global rejected_ids
    rejected_ids.clear()
    if os.path.exists(CSV_FILE):
        try:
            df = pd.read_csv(CSV_FILE)
            rejected_ids.update(df['Profile_ID'].astype(str))
            logger.info(f"Загружено {len(rejected_ids)} ID из CSV.")
        except Exception as e:
            logger.error(f"Ошибка загрузки CSV: {str(e)}")

def update_csv(profile_id):
    init_csv()
    new_row = {'Profile_ID': profile_id, 'Timestamp': time.time()}
    df = pd.DataFrame([new_row])
    df.to_csv(CSV_FILE, mode='a', header=False, index=False, encoding='utf-8')
    rejected_ids.add(profile_id)
    logger.info(f"CSV обновлён: добавлен ID {profile_id} с меткой времени {new_row['Timestamp']}")

def should_update_csv():
    logger.info("Проверка возможности обновления CSV...")
    if not os.path.exists(CSV_FILE):
        logger.info("CSV файл не существует, обновление разрешено.")
        return True
    last_modified = os.path.getmtime(CSV_FILE)
    current_time = time.time()
    if (current_time - last_modified) > UPDATE_INTERVAL:
        logger.info("Прошла неделя с последнего обновления CSV, обновление разрешено.")
        return True
    logger.info("Менее недели с последнего обновления CSV, обновление запрещено.")
    return False

def clean_expired_csv():
    if not os.path.exists(CSV_FILE):
        logger.info("CSV файл не существует, очистка не требуется.")
        return
    shutil.copy(CSV_FILE, f"{CSV_FILE}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    df = pd.read_csv(CSV_FILE)
    df = df[df['Timestamp'] >= (time.time() - EXPIRY_INTERVAL)]
    df.to_csv(CSV_FILE, index=False, encoding='utf-8')
    global rejected_ids
    rejected_ids = set(df['Profile_ID'].astype(str))
    logger.info("Устаревшие записи из CSV удалены.")

def is_profile_in_csv(profile_id):
    logger.info(f"Проверка ID {profile_id} в CSV...")
    return profile_id in rejected_ids

def login():
    global driver
    try:
        logger.info("Загрузка страницы логина...")
        driver.get(LOGIN_URL)
        logger.info("Страница логина загружена.")
        driver.refresh()
        login_field = wait_long.until(EC.presence_of_element_located((By.ID, "username")))
        logger.info("Поле логина найдено.")
        password_field = driver.find_element(By.ID, "password")
        logger.info("Поле пароля найдено.")
        login_field.send_keys(LOGIN)
        password_field.send_keys(PASSWORD)
        logger.info("Логин и пароль введены.")
        submit_button = wait_short.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button[type='submit']")))
        logger.info("Кнопка отправки найдена.")
        submit_button.click()
        logger.info("Кнопка отправки нажата.")
        wait_long.until(EC.presence_of_element_located((By.CSS_SELECTOR, "main")))
        logger.info("Успешный вход в систему.")
    except Exception as e:
        logger.error(f"Ошибка входа: {str(e)}")
        driver.quit()
        raise

def check_yandex_images(image_url, image_bytes):
    """Проверка изображения на фейки через Яндекс.Картинки в новой вкладке, сравнение первого изображения с помощью CLIP"""
    original_window = driver.current_window_handle
    try:
        logger.info(f"Проверка изображения в Яндекс.Картинках: {image_url}")
        # Загружаем исходное изображение в объект PIL
        original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Подготовка изображения для CLIP
        original_inputs = clip_processor(images=original_image, return_tensors="pt")
        with torch.no_grad():
            original_embedding = clip_model.get_image_features(**original_inputs).numpy()
        logger.info(f"Эмбеддинг исходного изображения получен: {original_embedding.shape}")

        # Открываем новую вкладку для Яндекс.Картинок
        driver.execute_script("window.open('https://yandex.ru/images/');")
        driver.switch_to.window(driver.window_handles[-1])
        wait_long.until(EC.presence_of_element_located((By.XPATH, "//input[@type='file']")))
        logger.info("Яндекс.Картинки загружены в новой вкладке.")

        # Загружаем изображение
        upload_button = driver.find_element(By.XPATH, "//input[@type='file']")
        temp_path = os.path.abspath("temp_image.jpg")
        original_image.save(temp_path)
        if not os.path.exists(temp_path):
            raise FileNotFoundError(f"Временный файл {temp_path} не создан.")
        upload_button.send_keys(temp_path)
        logger.info("Изображение загружено в Яндекс.Картинки.")

        # Ожидаем появления результатов поиска
        wait_long.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "div.MMImage.MMImage_type_cover.Thumb-Image"))
        )
        logger.info("Результаты поиска изображений загружены.")

        # Прокручиваем страницу для подгрузки изображений
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1)

        # Сохраняем HTML и скриншот для отладки
        driver.save_screenshot("yandex_step1_after_upload.png")
        with open("yandex_result.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        logger.info("Сохранены отладочные файлы: yandex_step1_after_upload.png, yandex_result.html")

        # Ищем элементы изображений
        image_elements = driver.find_elements(By.CSS_SELECTOR, "div.MMImage.MMImage_type_cover.Thumb-Image")
        logger.info(f"Найдено элементов изображений: {len(image_elements)}")

        valid_images = []
        for idx, element in enumerate(image_elements, 1):
            # Извлекаем URL из background-image
            bg_image = driver.execute_script("return window.getComputedStyle(arguments[0]).backgroundImage", element)
            if not bg_image or "url(" not in bg_image:
                logger.info(f"Пропуск элемента {idx}: нет background-image")
                continue
            # Парсим URL из background-image (удаляем url("..."))
            image_url = bg_image.replace('url("', '').replace('")', '').strip()
            if not image_url or "yandex.net" not in image_url or any(keyword in image_url.lower() for keyword in ["logo", "icon", "thumbnail"]):
                logger.info(f"Пропуск элемента {idx}: невалидный URL или логотип/иконка: {image_url}")
                continue
            valid_images.append((image_url, idx))
            logger.info(f"Валидное изображение {len(valid_images)}: {image_url}")

        if len(valid_images) < 1:
            logger.info(f"Найдено меньше 1 валидного изображения ({len(valid_images)}), изображение считается уникальным.")
            driver.close()
            driver.switch_to.window(original_window)
            return True, f"Изображение уникально (найдено {len(valid_images)} валидных изображений)", []

        logger.info(f"Выбираем первое валидное изображение: {valid_images[0][0]}")
        output_paths = []
        output_dir = "output"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Загружаем первое изображение
        target_url = valid_images[0][0]
        try:
            # Проверяем Content-Type перед загрузкой
            response = requests.head(target_url, timeout=10, verify=False, allow_redirects=True)
            content_type = response.headers.get('Content-Type', '').lower()
            if not content_type.startswith('image/'):
                logger.error(f"URL {target_url} не является изображением (Content-Type: {content_type})")
                driver.close()
                driver.switch_to.window(original_window)
                return True, f"Ошибка: первое изображение не является валидным (Content-Type: {content_type})", []

            # Загружаем изображение
            response = requests.get(target_url, timeout=15, verify=False, allow_redirects=True)
            response.raise_for_status()
            # Проверяем, что содержимое является изображением
            try:
                img = Image.open(io.BytesIO(response.content)).convert("RGB")
            except Exception as e:
                logger.error(f"Не удалось открыть изображение {target_url}: {str(e)}")
                driver.close()
                driver.switch_to.window(original_window)
                return True, f"Ошибка: не удалось открыть первое изображение ({str(e)})", []

            # Подготовка первого изображения для CLIP
            yandex_inputs = clip_processor(images=img, return_tensors="pt")
            with torch.no_grad():
                yandex_embedding = clip_model.get_image_features(**yandex_inputs).numpy()
            logger.info(f"Эмбеддинг первого изображения получен: {yandex_embedding.shape}")

            # Вычисляем косинусное расстояние и процент схожести
            cosine_distance = 1 - np.dot(original_embedding, yandex_embedding.T) / (
                np.linalg.norm(original_embedding) * np.linalg.norm(yandex_embedding)
            )
            similarity_percent = (1 - cosine_distance[0][0]) * 100
            logger.info(f"Косинусное расстояние: {cosine_distance[0][0]:.4f}, Схожесть: {similarity_percent:.2f}%")

            # Порог для определения схожести
            similarity_threshold = 87.0
            if similarity_percent > similarity_threshold:
                logger.info(f"Фейковое фото обнаружено: первое изображение слишком похоже (дистанция: {cosine_distance[0][0]:.4f}, схожесть: {similarity_percent:.2f}%, порог: {similarity_threshold})")
                driver.close()
                driver.switch_to.window(original_window)
                return False, f"Фейковое фото: первое изображение слишком похоже в Яндекс.Картинках (схожесть: {similarity_percent:.2f}%)", []

            # Сохраняем изображение на диск
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(output_dir, f"yandex_image_{timestamp}_1.jpg")
            img.save(output_path)
            logger.info(f"Первое изображение сохранено: {output_path}")
            output_paths.append(output_path)

            driver.close()
            driver.switch_to.window(original_window)
            logger.info("Первое изображение уникально.")
            return True, "Изображение уникально", output_paths

        except Exception as e:
            logger.error(f"Не удалось загрузить первое изображение {target_url}: {str(e)}")
            driver.close()
            driver.switch_to.window(original_window)
            return True, f"Ошибка проверки в Яндекс.Картинках: не удалось загрузить первое изображение ({str(e)})", []

    except TimeoutException:
        logger.error("Таймаут при ожидании загрузки. Страница не загрузилась или изображения не найдены.")
        driver.save_screenshot("yandex_error_timeout.png")
        with open("yandex_timeout.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        driver.close()
        driver.switch_to.window(original_window)
        return True, "Ошибка проверки в Яндекс.Картинках, пропуск этапа", []
    except NoSuchElementException:
        logger.error("Элемент не найден (ошибка загрузки или неверный селектор).")
        driver.save_screenshot("yandex_error_element.png")
        with open("yandex_element_error.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        driver.close()
        driver.switch_to.window(original_window)
        return True, "Ошибка проверки в Яндекс.Картинках, пропуск этапа", []
    except Exception as e:
        logger.error(f"Ошибка проверки в Яндекс.Картинках: {str(e)}")
        driver.save_screenshot("yandex_error_exception.png")
        with open("yandex_exception.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        driver.close()
        driver.switch_to.window(original_window)
        return True, "Ошибка проверки в Яндекс.Картинках, пропуск этапа", []
    finally:
        if os.path.exists("temp_image.jpg"):
            os.remove("temp_image.jpg")

def check_face_in_image(image_bytes, image_hash, processed_image_hashes, profile_gender=None, is_main_photo=False, check_faces=True):
    if image_hash in processed_image_hashes:
        logger.info(f"Изображение с хешем {image_hash} является дубликатом. Пропуск обработки.")
        return processed_image_hashes[image_hash]['is_valid'], processed_image_hashes[image_hash]['reason'], processed_image_hashes[image_hash]['person_detected']

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        logger.info("Изображение успешно загружено.")

        # 1. Обнаружение базовых меток
        label_response = rekognition.detect_labels(
            Image={'Bytes': image_bytes},
            MaxLabels=20,
            MinConfidence=70
        )
        stats['rekognition_calls'] += 1
        stats['rekognition_cost'] = stats['rekognition_calls'] * REKOGNITION_COST_PER_CALL
        labels = [(label['Name'], label['Confidence']) for label in label_response['Labels']]
        logger.info(f"Обнаруженные метки: {labels}")

        person_detected = any(label[0] == "Person" and label[1] > 90 for label in labels)
        if not person_detected:
            logger.info("Человек не обнаружен с уверенностью >90%.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Человек не обнаружен с достаточной уверенностью", 'person_detected': False}
            return False, "Человек не обнаружен с достаточной уверенностью", False

        # 2. Обнаружение лица
        face_response = rekognition.detect_faces(
            Image={'Bytes': image_bytes},
            Attributes=['ALL']
        )
        stats['rekognition_calls'] += 1
        stats['rekognition_cost'] = stats['rekognition_calls'] * REKOGNITION_COST_PER_CALL
        face_details = face_response['FaceDetails']
        face_count = len(face_details)
        logger.info(f"detect_faces обнаружил {face_count} лиц.")

        if face_count == 0:
            logger.info("Лица не обнаружены.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Фейковое фото: лицо не обнаружено", 'person_detected': person_detected}
            return False, "Фейковое фото: лицо не обнаружено", person_detected

        # 3. Возрастной порог
        age_high = face_details[0].get("AgeRange", {}).get("High", 0)
        logger.info(f"Максимальный возраст по оценке Rekognition: {age_high}")
        if age_high < 19:
            logger.info(f"Пользователь младше 21 года (оценка: {age_high}) — отклоняем.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Пользователь младше 21 года", 'person_detected': person_detected}
            return False, "Пользователь младше 21 года", person_detected

        # 4. Проверка наличия ребёнка с порогом уверенности >95%
        child_labels = ["Child", "Kid", "Baby"]
        for label, confidence in labels:
            if label in child_labels and confidence > 99.8:
                logger.info(f"Обнаружен ребёнок с уверенностью {confidence}%. Отклоняем.")
                processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Обнаружен ребёнок", 'person_detected': person_detected}
                return False, "Обнаружен ребёнок", person_detected

        # 5. Остальные проверки: насилие, арт, реклама и т.п.
        violence_labels = [
            "Weapon", "Gun", "Knife", "Weapon Violence", "Blood & Gore",
            "Explosions and Blasts", "Physical Violence", "Self-Harm"
        ]
        if any(label in violence_labels for label, _ in labels):
            logger.info("Обнаружен опасный контент.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Опасный контент (например, оружие, насилие)", 'person_detected': person_detected}
            return False, "Опасный контент (например, оружие, насилие)", person_detected

        non_real_labels = [
            "Cartoon", "Comics", "Anime", "Illustration", "", "Artwork", "Drawing",
            "Painting", "Animated", "Surrealism", "Synthetic", "Digital Art", "Anime"
        ]
        if any(label in non_real_labels for label, _ in labels):
            logger.info("Нереальное фото.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Нереальное фото (например, аниме, арт)", 'person_detected': person_detected}
            return False, "Нереальное фото (например, аниме, арт)", person_detected

        fake_labels = ["Model", "Fashion", "Perfect Skin"]
        if any(label in fake_labels for label, _ in labels if not (label == "Fashion" and _ <= 90)):
            logger.info("Возможный фейковый аккаунт.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Возможный фейковый аккаунт", 'person_detected': person_detected}
            return False, "Возможный фейковый аккаунт", person_detected

        ad_labels = ["Advertisement", "Logo", "Product", "Banner", "Website", "Package"]
        if any(label in ad_labels for label, _ in labels):
            logger.info("Обнаружена реклама.")
            processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Рекламный контент", 'person_detected': person_detected}
            return False, "Рекламный контент", person_detected

        # 6. Пол профиля
        if profile_gender:
            detected_gender = face_details[0]['Gender']['Value'].lower()
            logger.info(f"Профиль: {profile_gender} определено: {detected_gender}")
            if profile_gender.lower() != detected_gender:
                logger.info("Несовпадение пола.")
                processed_image_hashes[image_hash] = {
                'is_valid': False,
                'reason': "Несовпадение пола",
                'person_detected': person_detected
                }
                return False, "Несовпадение пола", person_detected

        # 7. Модерационные метки
        moderation_response = rekognition.detect_moderation_labels(
            Image={'Bytes': image_bytes},
            MinConfidence=60
        )
        stats['rekognition_calls'] += 1
        stats['rekognition_cost'] = stats['rekognition_calls'] * REKOGNITION_COST_PER_CALL
        moderation_labels = [(label['Name'], label['Confidence']) for label in moderation_response['ModerationLabels']]
        logger.info(f"Метки модерации: {moderation_labels}")

        explicit_nudity = [
            "Exposed Male Genitalia", "Exposed Female Genitalia", "Exposed Buttocks or Anus",
            "Exposed Female Nipple", "Explicit Sexual Activity", "Sex Toys"
        ]
        for label, conf in moderation_labels:
            if label in explicit_nudity and conf > 80:
                logger.info(f"Явная нагота: {label}")
                processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Явная нагота", 'person_detected': person_detected}
                return False, "Явная нагота", person_detected

        implied_nudity = [
            "Bare Back", "Partially Exposed Buttocks", "Partially Exposed Female Breast",
            "Obstructed Female Nipple", "Implied Nudity", "Kissing on the Lips",
            "Female Swimwear or Underwear"
        ]
        if is_main_photo:
            for label, conf in moderation_labels:
                if label in implied_nudity and conf > 90:
                    logger.info(f"Неявная нагота: {label}")
                    processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Неявная нагота на основном фото", 'person_detected': person_detected}
                    return False, "Неявная нагота на основном фото", person_detected

        logger.info("Фото прошло все проверки.")
        processed_image_hashes[image_hash] = {'is_valid': True, 'reason': "Фото соответствует требованиям", 'person_detected': person_detected}
        return True, "Фото соответствует требованиям", person_detected

    except Exception as e:
        logger.error(f"Ошибка обработки изображения: {str(e)}")
        processed_image_hashes[image_hash] = {'is_valid': False, 'reason': "Ошибка обработки изображения", 'person_detected': False}
        return False, "Ошибка обработки изображения", False

def query_gpt_4o(description):
    description_hash = hashlib.sha256(description.encode('utf-8')).hexdigest()
    if description_hash in description_cache:
        logger.info(f"Описание '{description}' найдено в кэше (хеш: {description_hash}).")
        return description_cache[description_hash]

    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    logger.info(f"Отправка описания в GPT-4o: {description}")
    moderation_task = """
    You are a content moderation assistant. Your task is to check the profile description for serious violations ONLY. Do not reject for playful or self-deprecating language.
    Strictly check for:
    1. Mentions of being under 18.
    2. Strong profanity, aggressive insults or hate speech.
   - If mild profanity is used in context and not directed at anyone, it's acceptable.
    3. Calls for violence, discrimination, or hate.
    4. Explicit intent to find only sexual partners or to offer intimate services.
    Return ONLY one number:
    - 0 if the text is acceptable.
    - 1 to 4 for the violation number found.
    Text: "{profile_description}"
    """
    payload = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": moderation_task.format(profile_description=description)}],
        "max_tokens": 15,
        "temperature": 0.3
    }
    for attempt in range(3):
        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=10)
            if response.status_code == 200:
                response_data = response.json()
                response_text = response_data["choices"][0]["message"]["content"].strip()
                logger.info(f"Сырой ответ GPT-4o: {response_text}")
                if response_text in {'0', '1', '2', '3', '4', '5'}:
                    result = int(response_text)
                    logger.info(f"Ответ GPT-4o: {result}")
                    # Извлечение реального количества токенов из ответа
                    input_tokens = response_data.get("usage", {}).get("prompt_tokens", 100)
                    output_tokens = response_data.get("usage", {}).get("completion_tokens", 2)
                    stats['gpt4o_input_tokens'] += input_tokens
                    stats['gpt4o_output_tokens'] += output_tokens
                    stats['gpt4o_cost'] = (
                        (stats['gpt4o_input_tokens'] / 1_000_000 * GPT4O_INPUT_COST_PER_MILLION) +
                        (stats['gpt4o_output_tokens'] / 1_000_000 * GPT4O_OUTPUT_COST_PER_MILLION)
                    )
                    description_cache[description_hash] = result
                    return result
                else:
                    logger.error(f"Некорректный ответ GPT-4o, не цифра 0-5: {response_text}")
                    return None
            elif response.status_code == 401:
                logger.error("Ошибка: Недействительный API-ключ OpenAI.")
                return None
            elif response.status_code == 429:
                logger.error(f"Ошибка: Превышен лимит запросов. Ожидание {2 ** attempt * 10} секунд...")
                time.sleep(2 ** attempt * 10)
            else:
                logger.error(f"Ошибка API: {response.status_code}, {response.text}")
                return None
        except requests.exceptions.RequestException as e:
            logger.error(f"Ошибка подключения к API: {str(e)}")
            time.sleep(2 ** attempt * 5)
    logger.error("Не удалось получить корректный ответ от GPT-4o после 3 попыток.")
    return None

def reject_profile(rejection_reason):
    global driver
    try:
        logger.info(f"Нажатие кнопки 'Отклонить' с причиной: {rejection_reason}...")
        reject_button = wait_short.until(EC.element_to_be_clickable(
            (By.XPATH, "/html/body/div[1]/div/main/div/div[2]/div[1]/div/div[4]/button[2]")
        ))
        reject_button.click()
        
        logger.info("Ожидание модального окна...")
        wait_short.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div[role='dialog']")))
        logger.info("Модальное окно открыто.")
        
        # Определяем селекторы для причин отклонения
        description_reasons = [
            "Избыточные знаки препинания",
            "Повторяющиеся буквы",
            "Слишком много специальных символов",
            "Слишком мало гласных",
            "Слишком короткое описание",
            "GPT-4o violation 1",
            "GPT-4o violation 2",
            "GPT-4o violation 3",
            "GPT-4o violation 4",
            "GPT-4o violation 5",
            "Ошибка GPT-4o",
            "Рекламный контент",
            "Profile in CSV"
        ]
        
        no_face_or_fake_reasons = [
            "Человек или лицо не обнаружены с достаточной уверенностью",
            "Человек не обнаружен с достаточной уверенностью",
            "Нереальное фото (например, аниме, арт)",
            "Возможный фейковый аккаунт",
            "Групповое фото",
            "Несовпадение пола",
            "Фейковое фото",
            "Фейковое фото: третье изображение слишком похоже в Яндекс.Картинках",
            "Таймаут при загрузке Яндекс.Картинок",
            "Ошибка проверки в Яндекс.Картинках",
            "Нет изображений"
        ]
        
        child_reasons = [
            "Обнаружен ребёнок",
            "Пользователь младше 21 года"
        ]
        
        violence_reasons = [
            "Опасный контент (например, оружие, насилие)"
        ]
        
        nudity_reasons = [
            "Явная нагота",
            "Неявная нагота на основном фото"
        ]
        
        # Выбор селектора в зависимости от причины
        if rejection_reason in description_reasons:
            radio_selector = ".MuiCheckbox-root > input:nth-child(1)"
        elif rejection_reason in child_reasons:
            radio_selector = "label.MuiFormControlLabel-root:nth-child(4) > span:nth-child(1) > input:nth-child(1)"
        elif rejection_reason in violence_reasons:
            radio_selector = "label.MuiFormControlLabel-root:nth-child(5) > span:nth-child(1) > input:nth-child(1)"
        elif rejection_reason in nudity_reasons:
            radio_selector = "label.MuiFormControlLabel-root:nth-child(6) > span:nth-child(1) > input:nth-child(1)"
        elif rejection_reason.startswith("Фейковое фото: третье изображение слишком похоже в Яндекс.Картинках"):
            radio_selector = "label.css-1jaw3da:nth-child(2) > span:nth-child(1) > input:nth-child(1)"
        else:
            radio_selector = "label.css-1jaw3da:nth-child(2) > span:nth-child(1) > input:nth-child(1)"
        
        logger.info(f"Выбор радио кнопки с селектором: {radio_selector}")

        try:
            radio_button = wait_short.until(EC.element_to_be_clickable((By.CSS_SELECTOR, radio_selector)))
            radio_button.click()
            logger.info("Радио кнопка нажата.")
        except Exception as e:
            logger.error(f"Ошибка клика по радио кнопке: {str(e)}")
            radio_button = driver.find_element(By.CSS_SELECTOR, radio_selector)
            driver.execute_script("arguments[0].click();", radio_button)
            logger.info("Радио кнопка нажата через JavaScript.")

        wait_short.until(EC.element_to_be_selected(driver.find_element(By.CSS_SELECTOR, radio_selector)))
        logger.info("Радио кнопка активирована.")

        try:
            confirm_reject = wait_short.until(EC.element_to_be_clickable(
                (By.CSS_SELECTOR, "div.MuiDialogActions-root button.MuiButton-containedError:not([disabled])")
            ))
            confirm_reject.click()
            logger.info("Кнопка 'Отклонить' в модальном окне нажата.")
        except Exception as e:
            logger.error(f"Ошибка клика по кнопке 'Отклонить' в модальном окне: {str(e)}")
            confirm_reject = driver.find_element(By.CSS_SELECTOR, "div.MuiDialogActions-root button.MuiButton-containedError:not([disabled])")
            driver.execute_script("arguments[0].click();", confirm_reject)
            logger.info("Кнопка 'Отклонить' в модальном окне нажата через JavaScript.")
        
        wait_short.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "div[role='dialog']")))
        logger.info("Модальное окно закрыто.")
        driver.back()
    except Exception as e:
        logger.error(f"Ошибка в reject_profile: {str(e)}")
        raise

def approve_profile():
    global driver
    try:
        logger.info("Нажатие кнопки 'Одобрить'...")
        approve_button = wait_short.until(EC.element_to_be_clickable(
            (By.CSS_SELECTOR, "button.MuiButton-contained:nth-child(1)")
        ))
        driver.execute_script("arguments[0].click();", approve_button)
        logger.info("Кнопка 'Одобрить' нажата через JavaScript.")

        logger.info("Ожидание модального окна одобрения...")
        wait_short.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".MuiDialog-root .MuiButton-containedSuccess.css-5zrdtn")))
        logger.info("Модальное окно одобрения открыто.")

        confirm_approve = wait_short.until(EC.element_to_be_clickable(
            (By.CSS_SELECTOR, "div.MuiDialogActions-root button.MuiButton-containedSuccess")
        ))
        driver.execute_script("arguments[0].click();", confirm_approve)
        logger.info("Кнопка 'Одобрить' в модальном окне нажата через JavaScript.")

        wait_short.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "div[role='dialog']")))
        logger.info("Модальное окно закрыто.")
        driver.back()
    except Exception as e:
        logger.error(f"Ошибка в approve_profile: {str(e)}")
        raise

def get_current_page():
    """Получение номера текущей страницы из пагинации."""
    try:
        current_page_element = wait_short.until(EC.presence_of_element_located((By.CSS_SELECTOR, "li.Mui-selected button")))
        current_page = int(current_page_element.text.strip())
        logger.info(f"Текущая страница: {current_page}")
        return current_page
    except Exception as e:
        logger.error(f"Ошибка получения текущей страницы: {str(e)}. Предполагаем страницу 1.")
        return 1

def navigate_to_page(target_page):
    """Функция для пролистывания до указанной страницы путём последовательного нажатия 'Далее'."""
    try:
        if target_page <= 1:
            logger.info("Запрошена страница 1, переход не требуется.")
            return True

        clicks_needed = target_page - 1
        logger.info(f"Необходимо выполнить {clicks_needed} кликов для перехода на страницу {target_page}.")

        for i in range(clicks_needed):
            logger.info(f"Попытка перехода на страницу {i + 2} (клик {i + 1}/{clicks_needed})...")
            try:
                # Нажимаем кнопку "Далее" без ожидания загрузки таблицы
                next_button = wait_short.until(EC.element_to_be_clickable(
                    (By.XPATH, "/html/body/div[1]/div/main/div/div[3]/div[2]/div/div[3]/button[2]")
                ))
                driver.execute_script("arguments[0].click();", next_button)
                logger.info("Нажата кнопка 'Далее' через JavaScript.")
                # Небольшая пауза для предотвращения слишком быстрого клика
                time.sleep(2)  # Reduced from 5 to 2 seconds
            except Exception as e:
                logger.error(f"Ошибка при клике на кнопку 'Далее' для страницы {i + 2}: {str(e)}")
                save_page_source(f"navigation_error_page_{i + 2}")
                return False

        logger.info(f"Успешно выполнено {clicks_needed} кликов для перехода на страницу {target_page}.")
        return True

    except Exception as e:
        logger.error(f"Критическая ошибка в навигации до страницы {target_page}: {str(e)}")
        save_page_source("navigation_critical_error")
        return False

def process_profile(start_page=1):
    global driver, stats
    try:
        logger.info(f"Загрузка страницы проверки профилей: {CHECK_URL}")
        driver.get(CHECK_URL)
        logger.info("Ожидание загрузки страницы...")
        wait_long.until(EC.presence_of_element_located((By.CSS_SELECTOR, "main")))
        logger.info("Страница загружена.")
        wait_long.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))
        logger.info("Таблица профилей загружена.")

        # Пролистываем до указанной стартовой страницы
        if start_page > 1:
            logger.info(f"Пролистывание до страницы {start_page}...")
            navigate_to_page(start_page)

        while True:
            logger.info("Поиск строк таблицы профилей...")
            try:
                wait_long.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, "table tbody tr")) > 0)
                rows = driver.find_elements(By.CSS_SELECTOR, "table tbody tr")

                if not rows:
                    logger.info("Нет строк в таблице.")
                    break

                for row in rows:
                    try:
                        profile_id = row.find_element(By.CSS_SELECTOR, "td:nth-child(1)").text.strip()
                        logger.info(f"Обработка профиля с ID {profile_id}...")

                        if profile_id in checked_profile_ids:
                            logger.info(f"ID профиля {profile_id} уже проверен, пропускаем.")
                            continue

                        status_label = row.find_element(By.CSS_SELECTOR, "span.MuiChip-label").text.strip()
                        logger.info(f"Статус профиля: {status_label}")
                        if status_label != "ОЖИДАЕТ ОБНОВЛЕНИЯ":
                            logger.info(f"ID профиля {profile_id} имеет статус {status_label}, пропускаем.")
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue

                        if is_profile_in_csv(profile_id):
                            logger.info(f"ID профиля {profile_id} найден в CSV, отклоняем.")
                            profile_button = wait_long.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "td:nth-child(6) button")))
                            driver.execute_script("arguments[0].click();", profile_button)
                            logger.info(f"Открыт профиль с ID {profile_id} для отклонения.")
                            reject_profile("Profile in CSV")
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['rejected_by_regex'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue

                        profile_button = wait_long.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "td:nth-child(6) button")))
                        driver.execute_script("arguments[0].click();", profile_button)
                        logger.info(f"Открыт профиль с ID {profile_id}.")

                        try:
                            gender_text = wait_short.until(EC.presence_of_element_located(
                                (By.CSS_SELECTOR, "p.MuiTypography-root:nth-child(3)")
                            )).text.strip()
                            profile_gender = gender_text.replace("Пол: ", "").lower()
                            if profile_gender == "мужской":
                                profile_gender = "male"
                            elif profile_gender == "женский":
                                profile_gender = "female"
                            else:
                                profile_gender = None
                            logger.info(f"Пол профиля: {profile_gender}")
                        except Exception as e:
                            logger.error(f"Ошибка извлечения пола: {str(e)}")
                            profile_gender = None

                        description = wait_short.until(EC.presence_of_element_located(
                            (By.XPATH, "/html/body/div[1]/div/main/div/div[2]/div[2]/div[1]/p")
                        )).text.strip()
                        logger.info(f"Описание профиля: {description}")
                        moderation_result = query_gpt_4o(description)
                        logger.info(f"Результат модерации GPT-4o: {moderation_result}")
                        if moderation_result is None:
                            logger.info(f"Профиль отклонён из-за ошибки GPT-4o.")
                            reject_profile("Ошибка GPT-4o")
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['rejected_by_gpt'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue
                        if moderation_result != 0:
                            if moderation_result == 1:
                                logger.info(f"Добавление ID {profile_id} в CSV из-за возраста < 18.")
                                update_csv(profile_id)
                            rejection_reason = f"GPT-4o violation {moderation_result}"
                            logger.info(f"Профиль отклонён по причине GPT-4o: {rejection_reason}")
                            reject_profile(rejection_reason)
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['rejected_by_gpt'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue

                        try:
                            logger.info("Поиск изображений профиля...")
                            image_elements = wait_short.until(EC.presence_of_all_elements_located(
                                (By.CSS_SELECTOR, "img.MuiCardMedia-img")
                            ))
                            image_urls = [img.get_attribute("src") for img in image_elements]
                            if not image_urls:
                                logger.info("Изображения не найдены.")
                                logger.info("Профиль отклонён: нет изображений.")
                                reject_profile("Нет изображений")
                                checked_profile_ids.add(profile_id)
                                stats['processed'] += 1
                                stats['rejected_by_images'] += 1
                                stats['total_profiles_processed'] += 1
                                print_stats()
                                continue
                            logger.info(f"Найдено изображений: {len(image_urls)}")
                        except Exception as e:
                            logger.error(f"Ошибка поиска изображений: {str(e)}")
                            logger.info("Профиль отклонён: нет изображений.")
                            reject_profile("Нет изображений")
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['rejected_by_images'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue

                        valid_image_found = False
                        person_found = False
                        processed_image_hashes = {}
                        for idx, image_url in enumerate(image_urls, 1):
                            response = requests.get(image_url, timeout=10, verify=False)
                            if response.status_code != 200:
                                logger.error(f"Ошибка загрузки изображения: {image_url}")
                                continue
                            image_bytes = response.content
                            image_hash = hashlib.sha256(image_bytes).hexdigest()

                            # Проверка изображения в Яндекс.Картинках
                            logger.info(f"Проверка изображения {idx} в Яндекс.Картинках: {image_url}")
                            is_yandex_valid, yandex_reason, yandex_image_paths = check_yandex_images(image_url, image_bytes)
                            if not is_yandex_valid:
                                logger.info(f"Профиль отклонён: {yandex_reason}")
                                reject_profile(yandex_reason)
                                checked_profile_ids.add(profile_id)
                                stats['processed'] += 1
                                stats['rejected_by_yandex'] += 1
                                stats['total_profiles_processed'] += 1
                                print_stats()
                                break

                            is_main_photo = (idx == 1)
                            check_faces_for_image = (idx == 1) or not person_found
                            logger.info(f"Проверка изображения {idx} в Rekognition: {image_url} (основное: {is_main_photo}, проверка лиц: {check_faces_for_image}, хэш: {image_hash})")
                            is_valid, reason, person_detected = check_face_in_image(image_bytes, image_hash, processed_image_hashes, profile_gender, is_main_photo, check_faces=check_faces_for_image)
                            if person_detected and is_valid:
                                person_found = True
                            if is_valid:
                                logger.info(f"Изображение {idx} прошло проверку.")
                                valid_image_found = True
                                break
                            logger.info(f"Изображение {idx} не прошло проверку: {reason}")
                            if "Обнаружен ребёнок" in reason or "Пользователь младше 21 года" in reason:
                                logger.info(f"Добавление ID {profile_id} в CSV из-за обнаружения ребёнка или возраста < 21.")
                                update_csv(profile_id)
                            reject_profile(reason)
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['rejected_by_images'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            break

                        if valid_image_found:
                            logger.info(f"Профиль с ID {profile_id} одобряется.")
                            approve_profile()
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue
                        else:
                            logger.info("Все изображения не прошли проверку, профиль отклоняется.")
                            reject_profile(reason)
                            checked_profile_ids.add(profile_id)
                            stats['processed'] += 1
                            stats['rejected_by_images'] += 1
                            stats['total_profiles_processed'] += 1
                            print_stats()
                            continue

                    except StaleElementReferenceException as e:
                        logger.error(f"Ошибка устаревшего элемента для профиля")
                        break
                    except Exception as e:
                        logger.error(f"Ошибка обработки строки с ID {profile_id}: {str(e)}")
                        continue

                try:
                    logger.info("Проверка наличия кнопки 'Далее'...")
                    next_button = wait_short.until(EC.element_to_be_clickable(
                        (By.XPATH, "/html/body/div[1]/div/main/div/div[3]/div[2]/div/div[3]/button[2]")
                    ))
                    driver.execute_script("arguments[0].click();", next_button)
                    logger.info("Переход на следующую страницу.")
                    wait_long.until(EC.staleness_of(rows[0] if rows else driver.find_element(By.CSS_SELECTOR, "table")))
                    wait_long.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))
                    continue
                except Exception as e:
                    logger.info(f"Кнопка 'Далее' не найдена")
                    break

            except StaleElementReferenceException as e:
                logger.error(f"Ошибка устаревшей таблицы: {str(e)}")
                driver.get(CHECK_URL)
                wait_long.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))
                continue
            except Exception as e:
                logger.error(f"Ошибка при загрузке таблицы: {str(e)}")
                save_page_source("table_error")
                break

        return False

    except Exception as e:
        logger.error(f"Ошибка в process_profile: {str(e)}")
        return False

def main():
    global driver
    if OPENAI_API_KEY == "YOUR_OPENAI_API_KEY":
        logger.error("Замените YOUR_OPENAI_API_KEY на действительный API-ключ OpenAI.")
        return
    if AWS_ACCESS_KEY_ID == "YOUR_AWS_ACCESS_KEY_ID" or AWS_SECRET_ACCESS_KEY == "YOUR_AWS_SECRET_ACCESS_KEY":
        logger.error("Замените AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY на действительные учётные данные AWS.")
        return
    
    # Добавлена поддержка аргумента --start_page для запуска бота с конкретной страницы
    parser = argparse.ArgumentParser(description="Модерация профилей с возможностью старта с указанной страницы.")
    parser.add_argument('--start_page', type=int, default=1, help="Номер страницы, с которой начинать обработку (по умолчанию 1).")
    args = parser.parse_args()

    try:
        load_rejected_ids()
        login()
        while True:
            try:
                logger.info("Запуск обработки профилей...")
                if not process_profile(start_page=args.start_page):
                    logger.info("Нет новых профилей или ошибка. Ожидание 10 секунд...")
                    time.sleep(3)  # Reduced from 5 to 3 seconds
            except (InvalidSessionIdException, WebDriverException) as e:
                logger.error(f"Ошибка WebDriver: {str(e)}. Перезапуск браузера...")
                driver.quit()
                driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)
                login()
                driver.get(CHECK_URL)
                wait_long.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))
    
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
        print_stats()
        driver.quit()

if __name__ == "__main__":
    main()