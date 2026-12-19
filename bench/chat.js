import http from 'k6/http';
import { check } from 'k6';

// Pick the target at run time: the mock directly, or the gateway.
const TARGET = __ENV.TARGET || 'http://localhost:8080';

export const options = {
  scenarios: {
    baseline: {
      executor: 'constant-arrival-rate', // open model
      rate: Number(__ENV.RATE || 500),
      timeUnit: '1s',
      duration: __ENV.DURATION || '60s',
      preAllocatedVUs: 100,
      maxVUs: 1000,
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.001'],     // the run fails if more than 0.1% of requests fail
  },
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
};

const body = JSON.stringify({
  model: 'fast',
  messages: [{ role: 'user', content: 'Say hello.' }],
});
const params = { headers: { 'Content-Type': 'application/json' } };

// One iteration = one request. k6 calls this RATE times per second.
export default function () {
  const res = http.post(`${TARGET}/v1/chat/completions`, body, params);
  check(res, { 'status is 200': (r) => r.status === 200 });
}