// Default to local backend; override with VITE_API_URL env var for other deployments
export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8002';