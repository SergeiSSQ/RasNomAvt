using System;
using Newtonsoft.Json;
using System.IO;
using System.Net.Http;
using System.Threading.Tasks;

namespace SmartYardWpf
{
    public class PythonRecognitionClient
    {
        private readonly HttpClient _httpClient;

        public PythonRecognitionClient()
        {
            _httpClient = new HttpClient();
            _httpClient.Timeout = TimeSpan.FromMinutes(5);
        }

        public async Task<RecognitionResult> RecognizeAsync(string imagePath)
        {
            using (var form = new MultipartFormDataContent())
            using (var fileStream = File.OpenRead(imagePath))
            {
                var fileContent = new StreamContent(fileStream);
                form.Add(fileContent, "file", Path.GetFileName(imagePath));

                var response = await _httpClient.PostAsync(
                    "http://127.0.0.1:8000/recognize",
                    form
                );

                response.EnsureSuccessStatusCode();

                string json = await response.Content.ReadAsStringAsync();
                return JsonConvert.DeserializeObject<RecognitionResult>(json);
            }
        }

        public async Task<RecognitionResult> RecognizeVideoAsync(string videoPath)
        {
            using (var form = new MultipartFormDataContent())
            using (var fileStream = File.OpenRead(videoPath))
            {
                var fileContent = new StreamContent(fileStream);
                form.Add(fileContent, "file", Path.GetFileName(videoPath));

                var response = await _httpClient.PostAsync(
                    "http://127.0.0.1:8000/recognize_video",
                    form
                );

                response.EnsureSuccessStatusCode();

                string json = await response.Content.ReadAsStringAsync();
                return JsonConvert.DeserializeObject<RecognitionResult>(json);
            }
        }
    }

    public class RecognitionResult
    {
        public string plate { get; set; }
        public string[] plates { get; set; }
        public double confidence { get; set; }
        public string rawText { get; set; }
        public bool vehicleDetected { get; set; }
        public int vehicleCount { get; set; }
        public string message { get; set; }
    }
}
