using System;
using System.Data.SQLite;
using System.IO;

namespace SmartYardWpf
{
    public class DatabaseService
    {
        private readonly string _connectionString;

        public DatabaseService()
        {
            string dbPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "smart_yard.db");
            _connectionString = $"Data Source={dbPath};Version=3;";
            InitializeDatabase();
        }

        private void InitializeDatabase()
        {
            using (var connection = new SQLiteConnection(_connectionString))
            {
                connection.Open();

                string sql = @"
CREATE TABLE IF NOT EXISTS CarEvents (
    Id INTEGER PRIMARY KEY AUTOINCREMENT,
    PlateNumber TEXT NOT NULL,
    EventType TEXT NOT NULL,
    EventTime TEXT NOT NULL,
    ImagePath TEXT
);";

                using (var command = new SQLiteCommand(sql, connection))
                {
                    command.ExecuteNonQuery();
                }
            }
        }

        public void SaveEvent(string plateNumber, string eventType, DateTime eventTime, string imagePath)
        {
            using (var connection = new SQLiteConnection(_connectionString))
            {
                connection.Open();

                string sql = @"
INSERT INTO CarEvents (PlateNumber, EventType, EventTime, ImagePath)
VALUES (@plate, @eventType, @eventTime, @imagePath);";

                using (var command = new SQLiteCommand(sql, connection))
                {
                    command.Parameters.AddWithValue("@plate", plateNumber);
                    command.Parameters.AddWithValue("@eventType", eventType);
                    command.Parameters.AddWithValue("@eventTime", eventTime.ToString("yyyy-MM-dd HH:mm:ss"));
                    command.Parameters.AddWithValue("@imagePath", imagePath ?? "");
                    command.ExecuteNonQuery();
                }
            }
        }
    }
}