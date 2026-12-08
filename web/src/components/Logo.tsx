import { cn } from "@/lib/utils";

/** The QuantOS mark: the gold Q on its dark tile. Decorative here, since it always sits next to the name. */
export function Logo({ className }: { className?: string }) {
  return <img src={`${import.meta.env.BASE_URL}logo-128.png`} alt="" aria-hidden width={128} height={128} className={cn("shrink-0 rounded-[22%]", className)} />;
}
