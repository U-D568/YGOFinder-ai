import os
import requests
import json

import dotenv


dotenv.load_dotenv("ai/.env")


res = requests.get(os.environ["CARD_LIST_URL"])
content = res.content.decode("utf-8")
jobj = json.loads(content)

print(res)

