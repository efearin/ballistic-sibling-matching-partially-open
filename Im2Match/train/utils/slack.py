import requests
import threading

# Oturumu açık tutarak TLS bağlantısını tekrar kullanır (çok daha hızlıdır)
_session = requests.Session()


def _send_slack_worker(msg: str):
    hookurl = 'https://hooks.slack.com/services/HIDDEN'
    try:
        # data='{"text":...}' yerine doğrudan json= kullanmak tırnak/boşluk hatalarını da önler
        # timeout=(connect_timeout, read_timeout)
        _session.post(hookurl, json={"text": msg}, timeout=(1.0, 2.0))
    except Exception as e:
        print(f"can not be sent: {msg} | Hata: {e}")


def send(msg):
    """Kodu hiç bekletmeden arka planda Slack'e basar."""
    print(f"send start background msg: {msg}")
    t = threading.Thread(
        target=_send_slack_worker, args=(str(msg),), daemon=True
    )
    t.start()

def send_sync(msg):
    """
    str yi essence slack kanalına bas
    :param msg:
    :return: none
    """
    hookurl = 'https://hooks.slack.com/services/HIDDEN'
    try:
        # (connect_timeout=0.8, read_timeout=1.5)
        response = _session.post(
            hookurl, json={"text": msg}, timeout=(0.8, 1.5)
        )
        return response.status_code == 200
    except requests.exceptions.RequestException as e:
        print(f"can not be sent: {msg} | Sebep: {e}")
        return False


    msg=str(msg)
    hookurl='https://hooks.slack.com/services/HIDDEN'
    payload ='{"text":"%s"}' %msg
    try:
        response = requests.post(hookurl,data=payload,timeout=2)
    except:
        print("can not be send: "+ msg )
    #print(response.text)