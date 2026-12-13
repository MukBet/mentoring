import whisper
import sys
import os

def transcribe_video(video_path: str, model_size: str = "medium"):
    if not os.path.exists(video_path):
        print(f"Ошибка: файл не найден — {video_path}")
        sys.exit(1)

    print(f"Загружаю модель Whisper ({model_size})...")
    model = whisper.load_model(model_size)

    print(f"Транскрибирую: {video_path}")
    print("Это может занять несколько минут для часового видео...")

    result = model.transcribe(video_path, language="ru", verbose=False)

    base_name = os.path.splitext(video_path)[0]
    output_path = base_name + "_transcript.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(result["text"])

    print(f"\nГотово! Текст сохранён в: {output_path}")
    print(f"Символов распознано: {len(result['text'])}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python transcribe.py <путь_к_видео>")
        sys.exit(1)

    video_file = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "medium"

    transcribe_video(video_file, model_name)