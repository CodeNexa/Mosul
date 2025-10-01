import os, time, json, random, redis
r = redis.from_url(os.getenv('REDIS_URL','redis://localhost:6379/0'))
def gen_event():
    return {'tx_id': str(random.randint(1000000,9999999)), 'amount': round(random.expovariate(1/5000),2),
            'src': 'acct_'+str(random.randint(1,2000)), 'dst': 'acct_'+str(random.randint(2001,4000)),
            'duration': random.randint(1,600), 'is_internal': 1 if random.random()<0.7 else 0, 'ts': int(time.time())}
def main():
    while True:
        r.rpush('events', json.dumps(gen_event())); time.sleep(0.02)
if __name__=='__main__': main()
