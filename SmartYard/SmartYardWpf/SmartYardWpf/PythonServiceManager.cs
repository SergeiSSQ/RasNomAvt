using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Threading.Tasks;

namespace SmartYardWpf
{
    public class PythonServiceManager
    {
        private Process serviceProcess;

        private const string ServiceUrl = "http://127.0.0.1:8000/docs";

        private readonly string serviceFolder;
        private readonly string pythonExePath;
        private readonly string serverFilePath;
  
        public PythonServiceManager()
        {
            string appFolder = AppDomain.CurrentDomain.BaseDirectory;

            serviceFolder = FindRecognitionServiceFolder(appFolder);
            pythonExePath = Path.Combine(serviceFolder, "venv", "Scripts", "python.exe");
            serverFilePath = Path.Combine(serviceFolder, "server.py");
        }

        public async Task StartAsync()
        {
            if (await IsServiceRunningAsync())
                return;

            if (!Directory.Exists(serviceFolder))
                throw new Exception("Не найдена папка recognition_service рядом с программой или выше по папкам.");

            if (!File.Exists(pythonExePath))
                throw new Exception("Не найден python.exe в recognition_service\\venv\\Scripts.");

            if (!File.Exists(serverFilePath))
                throw new Exception("Не найден файл recognition_service\\server.py.");



            ProcessStartInfo startInfo = new ProcessStartInfo
            {
                FileName = pythonExePath,
                Arguments = "server.py",
                WorkingDirectory = serviceFolder,
                UseShellExecute = true,
                CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Normal
            };

            serviceProcess = Process.Start(startInfo);

            for (int i = 0; i < 180; i++)
            {
                if (await IsServiceRunningAsync())
                    return;

                await Task.Delay(1000);
            }

            throw new Exception("Python-сервис не успел запуститься.");
        }

        public void Stop()
        {
            try
            {
                if (serviceProcess != null && !serviceProcess.HasExited)
                {
                    serviceProcess.Kill();
                    serviceProcess.Dispose();
                }
            }
            catch
            {
            }
        }

        public async Task<bool> IsServiceRunningAsync()
        {
            try
            {
                using (HttpClient client = new HttpClient())
                {
                    client.Timeout = TimeSpan.FromSeconds(2);
                    HttpResponseMessage response = await client.GetAsync(ServiceUrl);
                    return response.IsSuccessStatusCode;
                }
            }
            catch
            {
                return false;
            }
        }

        private string FindRecognitionServiceFolder(string startFolder)
        {
            DirectoryInfo directory = new DirectoryInfo(startFolder);
            string fallback = null;

            while (directory != null)
            {
                string candidate = Path.Combine(directory.FullName, "recognition_service");

                if (Directory.Exists(candidate))
                {
                    if (fallback == null)
                        fallback = candidate;

                    if (!directory.FullName.Contains(Path.Combine("bin", "Debug")))
                        return candidate;
                }

                directory = directory.Parent;
            }

            return fallback ?? Path.Combine(startFolder, "recognition_service");
        }
    }
}
