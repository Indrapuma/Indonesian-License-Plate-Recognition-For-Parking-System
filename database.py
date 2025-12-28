import sqlite3
from datetime import datetime

class ParkingDatabase:
    def __init__(self, db_path="parking.db"):
        self.db_path = db_path
        self.init_db()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def init_db(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Parking logs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS parking_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL,
                entry_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                exit_time DATETIME,
                status TEXT DEFAULT 'IN'
            )
        ''')
        
        conn.commit()
        conn.close()

    def log_vehicle(self, plate_number):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # 1. Check the last status of this vehicle
        cursor.execute('''
            SELECT id, status, entry_time 
            FROM parking_logs 
            WHERE plate_number = ? 
            ORDER BY entry_time DESC LIMIT 1
        ''', (plate_number,))
        row = cursor.fetchone()
        
        action = "NONE"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if row:
            log_id, status, last_time_str = row
            last_time = datetime.strptime(last_time_str, "%Y-%m-%d %H:%M:%S")
            seconds_passed = (datetime.now() - last_time).total_seconds()
            
            if status == 'IN':
                # Vehicle is inside, can only EXIT after a cooldown (e.g. 30s)
                if seconds_passed > 10:
                    cursor.execute("UPDATE parking_logs SET exit_time = ?, status = 'OUT' WHERE id = ?", 
                                   (now_str, log_id))
                    action = "EXIT"
                else:
                    action = "DUPLICATE" # Still in cooldown after entry
            else:
                # Last status was OUT, so it must be entering again (ENTRY)
                # Avoid duplicate entry logs within 1 minute
                if seconds_passed > 60:
                    cursor.execute("INSERT INTO parking_logs (plate_number, entry_time, status) VALUES (?, ?, 'IN')", 
                                   (plate_number, now_str))
                    action = "ENTRY"
                else:
                    action = "DUPLICATE"
        else:
            # First time seeing this vehicle, must be ENTRY
            cursor.execute("INSERT INTO parking_logs (plate_number, entry_time, status) VALUES (?, ?, 'IN')", 
                           (plate_number, now_str))
            action = "ENTRY"
                
        conn.commit()
        conn.close()
        return action

    def get_active_vehicles(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT plate_number, entry_time FROM parking_logs WHERE status = 'IN' ORDER BY entry_time DESC")
        vehicles = cursor.fetchall()
        conn.close()
        return vehicles

    def get_all_logs(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT plate_number, entry_time, exit_time, status FROM parking_logs ORDER BY entry_time DESC")
        logs = cursor.fetchall()
        conn.close()
        return logs

if __name__ == "__main__":
    db = ParkingDatabase()
    print("Parking database initialized.")
