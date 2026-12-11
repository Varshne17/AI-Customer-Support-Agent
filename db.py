import sqlite3, json, datetime
con = sqlite3.connect("tickets.db", check_same_thread=False)
con.row_factory = sqlite3.Row
con.execute("""CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT,
query TEXT, intent TEXT, sentiment TEXT, reason TEXT, needs_approval INTEGER, bot_reply TEXT,
sources TEXT, status TEXT, agent_note TEXT)""")

def create_ticket(s):
    cur = con.execute("INSERT INTO tickets(created,query,intent,sentiment,reason,needs_approval,bot_reply,sources,status) VALUES(?,?,?,?,?,?,?,?,?)",
        (datetime.datetime.now().isoformat(timespec="seconds"), s["query"], s["intent"], s["sentiment"], s["reason"],
         int(s["needs_approval"]), s["answer"], json.dumps(s.get("sources", [])), "open"))
    con.commit(); return cur.lastrowid

def list_tickets():
    return [dict(r) for r in con.execute("SELECT * FROM tickets ORDER BY id DESC")]

def update_ticket(tid, status, note):
    con.execute("UPDATE tickets SET status=?, agent_note=? WHERE id=?", (status, note, tid)); con.commit()
