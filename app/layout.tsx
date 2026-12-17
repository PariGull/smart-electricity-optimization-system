import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "Smart Electricity Consumption Optimizer",
  description: "Optimize household electricity usage across tariff periods using linear programming.",
};
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
