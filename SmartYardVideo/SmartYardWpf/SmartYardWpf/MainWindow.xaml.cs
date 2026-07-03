using Microsoft.Win32;
using System;
using System.Net.Http;
using System.Windows;
using System.Windows.Media.Imaging;

namespace SmartYardWpf
{
    public partial class MainWindow : Window
    {
        private string selectedImagePath;
        private string selectedVideoPath;
        private bool videoMode;

        private readonly PythonRecognitionClient recognitionClient;
        private readonly DatabaseService databaseService;
        private readonly PythonServiceManager pythonServiceManager;

        public MainWindow()
        {
            InitializeComponent();

            recognitionClient = new PythonRecognitionClient();
            databaseService = new DatabaseService();
            pythonServiceManager = new PythonServiceManager();

            LoadImageButton.IsEnabled = false;
            LoadVideoButton.IsEnabled = false;
            RecognizeButton.IsEnabled = false;

            Loaded += MainWindow_Loaded;
            Closing += MainWindow_Closing;

            StatusTextBlock.Text = "Запуск сервиса...";
        }

        private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
        {
            try
            {
                await pythonServiceManager.StartAsync();

                LoadImageButton.IsEnabled = true;
                LoadVideoButton.IsEnabled = true;
                RecognizeButton.IsEnabled = true;

                StatusTextBlock.Text = "Выберите фото или видео";
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Не удалось запустить Python-сервис: " + ex.Message,
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error
                );

                StatusTextBlock.Text = "Ошибка запуска сервиса";
            }
        }

        private void MainWindow_Closing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            pythonServiceManager.Stop();
        }

        private void LoadImageButton_Click(object sender, RoutedEventArgs e)
        {
            OpenFileDialog dialog = new OpenFileDialog
            {
                Title = "Выберите фото автомобиля",
                Filter = "Изображения|*.jpg;*.jpeg;*.png;*.bmp"
            };

            if (dialog.ShowDialog() == true)
            {
                selectedImagePath = dialog.FileName;
                selectedVideoPath = null;
                videoMode = false;
                DisplayImage(selectedImagePath);

                PlateTextBlock.Text = "Номер: -";
                DateTimeTextBlock.Text = "Дата и время: -";
                AllTextBox.Text = "";
                StatusTextBlock.Text = "Фото загружено";
            }
        }

        private void LoadVideoButton_Click(object sender, RoutedEventArgs e)
        {
            OpenFileDialog dialog = new OpenFileDialog
            {
                Title = "Выберите видео",
                Filter = "Видео|*.mp4;*.avi;*.mov;*.mkv;*.wmv"
            };

            if (dialog.ShowDialog() == true)
            {
                selectedVideoPath = dialog.FileName;
                selectedImagePath = null;
                videoMode = true;
                CarImage.Source = null;

                PlateTextBlock.Text = "Номер: -";
                DateTimeTextBlock.Text = "Дата и время: -";
                AllTextBox.Text = $"Видео загружено:\n{selectedVideoPath}";
                StatusTextBlock.Text = "Видео загружено";
            }
        }

        private void DisplayImage(string path)
        {
            BitmapImage bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.UriSource = new Uri(path);
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.EndInit();

            CarImage.Source = bitmap;
        }

        private async void RecognizeButton_Click(object sender, RoutedEventArgs e)
        {
            if (!videoMode && string.IsNullOrWhiteSpace(selectedImagePath))
            {
                MessageBox.Show(
                    "Сначала выберите фотографию или видео.",
                    "Внимание",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information
                );
                return;
            }

            if (videoMode && string.IsNullOrWhiteSpace(selectedVideoPath))
            {
                MessageBox.Show(
                    "Сначала выберите видео.",
                    "Внимание",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information
                );
                return;
            }

            RecognizeButton.IsEnabled = false;
            LoadImageButton.IsEnabled = false;
            LoadVideoButton.IsEnabled = false;

            try
            {
                StatusTextBlock.Text = videoMode
                    ? "Распознавание видео..."
                    : "Распознавание...";

                RecognitionResult result = videoMode
                    ? await recognitionClient.RecognizeVideoAsync(selectedVideoPath)
                    : await recognitionClient.RecognizeAsync(selectedImagePath);

                DateTime now = DateTime.Now;
                string sourcePath = videoMode ? selectedVideoPath : selectedImagePath;
                string sourceName = videoMode ? "Видео" : "Фото";

                DateTimeTextBlock.Text = $"Дата и время: {now:dd.MM.yyyy HH:mm:ss}";

                if (!result.vehicleDetected)
                {
                    PlateTextBlock.Text = "Автомобиль не обнаружен";
                    AllTextBox.Text =
                        $"{result.message}\n\n" +
                        "Номер не сохранен в базу, потому что автомобиль не найден.\n\n" +
                        $"OCR текст:\n{result.rawText}";
                    StatusTextBlock.Text = "Автомобиль не обнаружен";
                    return;
                }

                if (result.plates == null || result.plates.Length == 0)
                {
                    PlateTextBlock.Text = "Номер: не найден";
                    AllTextBox.Text =
                        $"{result.message}\n" +
                        "Автомобиль обнаружен: да\n\n" +
                        $"OCR текст:\n{result.rawText}";
                    StatusTextBlock.Text = "Номер не найден";
                    return;
                }

                PlateTextBlock.Text = result.plates.Length == 1
                    ? $"Номер: {result.plates[0]}"
                    : $"Найдено номеров: {result.plates.Length}";

                foreach (string plate in result.plates)
                {
                    databaseService.SaveEvent(
                        plate,
                        "Въезд",
                        now,
                        sourcePath
                    );
                }

                AllTextBox.Text =
                    $"Найденные номера:\n{string.Join("\n", result.plates)}\n\n" +
                    $"{sourceName}: {sourcePath}\n" +
                    "Автомобиль обнаружен: да\n" +
                    $"Событие: Въезд\n" +
                    $"Уверенность: {result.confidence:P1}\n" +
                    $"Время: {now:dd.MM.yyyy HH:mm:ss}\n\n" +
                    $"OCR текст:\n{result.rawText}";

                StatusTextBlock.Text = "Готово";
            }
            catch (HttpRequestException)
            {
                MessageBox.Show(
                    "Python-сервис не отвечает. Проверьте, что он запущен.",
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error
                );

                StatusTextBlock.Text = "Python-сервис не отвечает";
            }
            catch (System.Threading.Tasks.TaskCanceledException)
            {
                MessageBox.Show(
                    "Распознавание заняло слишком много времени. Попробуйте фото меньшего размера или перезапустите Python-сервис.",
                    "Превышено время ожидания",
                    MessageBoxButton.OK,
                    MessageBoxImage.Warning
                );

                StatusTextBlock.Text = "Превышено время ожидания";
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    ex.Message,
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error
                );

                StatusTextBlock.Text = "Ошибка";
            }
            finally
            {
                RecognizeButton.IsEnabled = true;
                LoadImageButton.IsEnabled = true;
                LoadVideoButton.IsEnabled = true;
            }
        }
    }
}
