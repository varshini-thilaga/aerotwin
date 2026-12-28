/** Set VITE_API_URL (for example http://localhost:8000) to talk to the backend. Empty means fixture mode. */
export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined) ?? "";
export const apiEnabled: boolean = API_URL !== "";
