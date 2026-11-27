import http from 'k6/http';
import { check, sleep } from 'k6';

const BASE_URL = (__ENV.BASE_URL || 'http://localhost').replace(/\/$/, '');
const API_KEY = __ENV.API_KEY || 'CHANGE_ME_LOCAL_API_KEY';

export const options = {
  vus: 50,
  duration: '30s',
  thresholds: {
    http_req_duration: ['p(95)<200'],
    http_req_failed: ['rate<0.01'],
  },
};

const PAYLOADS = [
  {
    no_of_dependents: 2,
    education: 'Graduate',
    self_employed: 'No',
    income_annum: 9600000,
    loan_amount: 29900000,
    loan_term: 12,
    cibil_score: 778,
    residential_assets_value: 2400000,
    commercial_assets_value: 17600000,
    luxury_assets_value: 22700000,
    bank_asset_value: 8000000,
  },
  {
    no_of_dependents: 3,
    education: 'Not Graduate',
    self_employed: 'Yes',
    income_annum: 4100000,
    loan_amount: 12200000,
    loan_term: 8,
    cibil_score: 417,
    residential_assets_value: 2700000,
    commercial_assets_value: 2200000,
    luxury_assets_value: 8800000,
    bank_asset_value: 3300000,
  },
  {
    cibil_score: 710,
    income_annum: 6500000,
    loan_amount: 18000000,
    loan_term: 10,
    education: 'Graduate',
    self_employed: 'No',
    bank_asset_value: null,
  },
];

export default function () {
  const payload = PAYLOADS[(__VU + __ITER) % PAYLOADS.length];
  const url = `${BASE_URL}/api/v1/predict`;
  const params = {
    headers: {
      'Content-Type': 'application/json',
      'X-API-Key': API_KEY,
    },
    tags: { endpoint: 'predict' },
  };

  const res = http.post(url, JSON.stringify(payload), params);

  check(res, {
    'status is 200': (r) => r.status === 200,
    'has valid decision field': (r) => {
      try {
        const body = r.json();
        return body && (body.decision === 'Approved' || body.decision === 'Rejected');
      } catch (_) {
        return false;
      }
    },
    'has approval_probability in [0, 1]': (r) => {
      try {
        const body = r.json();
        return (
          typeof body.approval_probability === 'number' &&
          body.approval_probability >= 0 &&
          body.approval_probability <= 1
        );
      } catch (_) {
        return false;
      }
    },
  });

  sleep(0.1);
}
